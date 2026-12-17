#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0

# Run a cugraph-gnn source build in a RAPIDS ci-conda CUDA 13 ARM64 image.
#
# The host-side script bind-mounts the selected RAPIDS dependencies.yaml over
# the repository's dependencies.yaml. The container then generates an env,
# builds with build.sh, runs a small smoke test, and leaves an interactive
# shell open for investigation.

set -Eeuo pipefail

readonly RAPIDS_SMOKE_DEFAULT_IMAGE="rapidsai/ci-conda:27.02-cuda13.3.0-ubuntu26.04-py3.14"
readonly RAPIDS_SMOKE_DEFAULT_MATRIX="cuda=13.3;arch=aarch64;py=3.14;require_gpu=true"
readonly RAPIDS_SMOKE_DEFAULT_FILE_KEY="all"
readonly RAPIDS_SMOKE_DEFAULT_ENV_NAME="cugraph_gnn_build"
readonly RAPIDS_SMOKE_DEFAULT_CONTAINER_NAME="wm_dev_scada_cugraph_gnn"

usage() {
  cat <<'EOF'
Usage:
  run_rapids_ci_arm64.sh --dependencies FILE --appl-dataset-dir DIR [options]

Required:
  -d, --dependencies FILE   RAPIDS dependency-generator YAML file.
  -a, --appl-dataset-dir DIR Directory containing the input feature dataset

Options:
  -r, --repo DIR            cugraph-gnn checkout (default: current directory).
  -i, --image IMAGE         RAPIDS ci-conda image.
                            Default:
                              rapidsai/ci-conda:26.10-cuda13.3.0-ubuntu26.04-py3.14
      --container-name NAME Docker container name
                            (default: wm_dev_scada_cugraph_gnn).
  -k, --file-key KEY        dependencies.yaml file key (default: all).
  -m, --matrix MATRIX       Generator matrix selectors. By default, CUDA and
                            Python versions are derived from --image.
                            GPU PyTorch and runtime dependencies are enabled
                            unless require_gpu= or no_pytorch= is supplied.
                            Fallback:
                              cuda=13.3;arch=aarch64;py=3.14;require_gpu=true.
  -n, --env-name NAME       Conda environment name (default: cugraph_gnn_build).
      --build-arg ARG       Pass one argument to build.sh; repeat as needed.
                            With none, build.sh performs its default full build.
      --extra-dependencies SPECS
                            Comma-separated additional conda package specs to
                            install in the build environment. Repeatable.
      --cuda-root DIR       Host CUDA toolkit root. By default, use
                            /usr/local/cuda or the newest /usr/local/cuda-*.
      --nsys-root DIR       Host Nsight Systems root containing bin/nsys.
                            By default, derive it from PATH or use the newest
                            /opt/nvidia/nsight-systems/* installation.
      --clean               Compatibility flag; cleaning is always performed.
      --no-pull             Do not run 'docker pull' first.
      --no-shell            Exit after success instead of opening a shell.
  -h, --help                Show this help.

Examples:
  ./run_rapids_ci_arm64.sh \
    --repo "$PWD" \
    --appl-dataset-dir=/mnt/your_fs \
    --dependencies "$PWD/dependencies.yaml"

  ./run_rapids_ci_arm64.sh \
    -r /src/scada-cugraph-gnn \
    -d /tmp/fixed-dependencies.yaml \
    --file-key all \
    --matrix 'cuda=13.3;arch=aarch64;py=3.14' \
    --appl-dataset-dir=/mnt/your_fs \
    --clean

  ./run_rapids_ci_arm64.sh \
    -d ./dependencies.yaml \
    --appl-dataset-dir=/mnt/your_fs \
    --extra-dependencies 'torchdata,ogb' \
    --build-arg libwholegraph \
    --build-arg pylibwholegraph

Notes:
  * Run this from an interactive terminal on the ARM64 GPU host.
  * The repository is mounted read/write because build.sh creates artifacts.
  * The default 'all' dependency set installs the complete build, test, and
    GPU runtime environment, including PyTorch and PyTorch Geometric.
  * The dependency file is mounted read-only as the repository's
    /workspace/dependencies.yaml inside the container.
  * The launcher requires the SCADA/MPS/library/dataset source paths from the
    supplied GB200 docker example to exist on the host.
  * On failure, the script opens an interactive shell in the failed container.
  * Once the environment is ready, restarting the retained container opens
    that environment without recreating it or rerunning the build.
  * The named container is retained after exit. Re-enter it with
    'docker start -ai wm_dev_scada_cugraph_gnn', or remove it with
    'docker rm wm_dev_scada_cugraph_gnn'.
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

log() {
  printf '\n==> %s\n' "$*"
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

configure_inside_build_environment() {
  export PREFIX="$CONDA_PREFIX"
  export CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"
  export PARALLEL_LEVEL="${PARALLEL_LEVEL:-$(nproc)}"
  # Use the mounted toolkit for CMake, Python extension builds, and shell tools.
  export CUDA_HOME="${RAPIDS_CUDA_ROOT:?missing RAPIDS_CUDA_ROOT}"
  export CUDA_PATH="$CUDA_HOME"
  export CUDAToolkit_ROOT="$CUDA_HOME"
  export CUDACXX="$CUDA_HOME/bin/nvcc"
  export PATH="$CUDA_HOME/bin:$PATH"
  # Local source installs use unsuffixed RAPIDS package names.
  export RAPIDS_MATRIX_ENTRY="${RAPIDS_MATRIX_ENTRY:-cuda_suffixed=false;use_cuda_wheels=true}"
}

prepare_inside_shell_rc() {
  local shell_rc=$1

  # --rcfile keeps the image's .bashrc from reactivating base while restoring
  # Conda's shell function in the interactive child. Reactivation is harmless
  # when the requested environment is already active and makes subsequent
  # `conda activate` / `conda deactivate` commands work as expected.
  {
    printf '%s\n' 'source /opt/conda/etc/profile.d/conda.sh'
    printf '%s\n' 'if [[ -r /opt/conda/etc/profile.d/mamba.sh ]]; then'
    printf '%s\n' '  source /opt/conda/etc/profile.d/mamba.sh'
    printf '%s\n' 'elif [[ -x /opt/conda/bin/mamba ]]; then'
    printf '%s\n' '  eval "$(/opt/conda/bin/mamba shell hook -s bash)"'
    printf '%s\n' 'fi'
    printf '%s\n' 'conda activate "${RAPIDS_ENV_NAME}"'
    declare -f configure_inside_build_environment
    printf '%s\n' 'configure_inside_build_environment'
  } >"$shell_rc"
}

inside_error() {
  local rc=$?
  local shell_rc=/tmp/rapids-smoke-shell.bashrc
  trap - ERR
  printf '\nBUILD PIPELINE FAILED (exit %d).\n' "$rc" >&2
  if [[ "${KEEP_SHELL:-1}" == "1" && -t 0 ]]; then
    printf 'Opening an interactive shell with the build environment active. Exit it to return the failure status.\n' >&2
    printf 'python: %s\n' "$(command -v python)" >&2
    set +e
    prepare_inside_shell_rc "$shell_rc"
    bash --noprofile --rcfile "$shell_rc" -i
  fi
  exit "$rc"
}

inside_die() {
  printf 'ERROR: %s\n' "$*" >&2
  return 2
}

inside_require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    inside_die "Required command is not present in the container: $1"
  fi
}

inside_container() {
  local file_key=${RAPIDS_FILE_KEY:?missing RAPIDS_FILE_KEY}
  local matrix=${RAPIDS_MATRIX:?missing RAPIDS_MATRIX}
  if [[ "${WHOLEGRAPH_SCADA_NVRTC:-}" == "1" ]]; then
    matrix+=";scada_nvrtc=true"  # NVRTC and nvJitLink for the NVRTC build (dependencies.yaml)
  fi
  local env_name=${RAPIDS_ENV_NAME:?missing RAPIDS_ENV_NAME}
  local state_dir=/var/lib/rapids-smoke
  local extra_dependencies_csv=${RAPIDS_EXTRA_DEPENDENCIES:-}
  local -a build_args=("$@")
  local -a extra_dependencies=()
  local -a explicit_targets=()
  local -a smoke_modules=()
  local -a matrix_fields=()
  local env_file="/tmp/${env_name}.yaml"
  local pinned_env_file="/tmp/${env_name}.pinned.yaml"
  local arg matrix_field expected_python=""

  if [[ -n "$extra_dependencies_csv" ]]; then
    IFS=',' read -r -a extra_dependencies <<<"$extra_dependencies_csv"
    for arg in "${!extra_dependencies[@]}"; do
      # Trim leading and trailing whitespace while retaining conda version
      # operators and channel-qualified package specs verbatim.
      extra_dependencies[$arg]=${extra_dependencies[$arg]#"${extra_dependencies[$arg]%%[![:space:]]*}"}
      extra_dependencies[$arg]=${extra_dependencies[$arg]%"${extra_dependencies[$arg]##*[![:space:]]}"}
      [[ -n "${extra_dependencies[$arg]}" ]] ||
        inside_die "--extra-dependencies contains an empty package spec"
    done
  fi

  for arg in "${build_args[@]}"; do
    case "$arg" in
      libwholegraph|pylibwholegraph|cugraph-pyg|tests|benchmarks|all)
        explicit_targets+=("$arg")
        ;;
    esac
  done

  IFS=';' read -r -a matrix_fields <<<"$matrix"
  for matrix_field in "${matrix_fields[@]}"; do
    if [[ "$matrix_field" == py=* ]]; then
      expected_python=${matrix_field#py=}
      break
    fi
  done
  [[ -n "$expected_python" ]] || inside_die "Dependency matrix must contain a py= selector"

  trap inside_error ERR

  if [[ ! -f /opt/conda/etc/profile.d/conda.sh ]]; then
    inside_die "The image does not contain /opt/conda/etc/profile.d/conda.sh"
  fi
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh

  cd /workspace
  if [[ ! -x ./build.sh ]]; then
    inside_die "The mounted repository does not contain an executable build.sh"
  fi
  if [[ ! -r ./dependencies.yaml ]]; then
    inside_die "The mounted dependency file is not readable"
  fi

  if [[ -f "$state_dir/environment-ready" ]]; then
    log "Reuse existing build environment: ${env_name}"
    set +u
    conda activate "$env_name"
    set -u
    configure_inside_build_environment
    if [[ "${KEEP_SHELL:-1}" == "1" ]]; then
      local shell_rc=/tmp/rapids-smoke-shell.bashrc
      prepare_inside_shell_rc "$shell_rc"
      exec bash --noprofile --rcfile "$shell_rc" -i
    fi
    [[ -f "$state_dir/build-complete" ]] ||
      inside_die "The environment is ready, but the previous build did not pass."
    return 0
  fi

  inside_require_command rapids-dependency-file-generator
  inside_require_command nvidia-smi

  # Nsight Systems launches CudaGpuInfoDumper to discover GPU metadata. The
  # RAPIDS Ubuntu 26.04 image does not include libcap.so.2, and Nsight reports
  # the resulting loader failure only as a Boost "input stream error".
  if ! dpkg-query -W -f='${Status}\n' libcap2 2>/dev/null |
    grep -qx 'install ok installed'; then
    inside_require_command apt-get
    log "Install Nsight Systems runtime dependency: libcap2"
    apt-get update
    DEBIAN_FRONTEND=noninteractive \
      apt-get install --yes --no-install-recommends libcap2
    rm -rf /var/lib/apt/lists/*
  fi

  apt update && apt install linux-libc-dev

  log "Container and GPU"
  printf 'architecture: %s\n' "$(uname -m)"
  printf 'image: %s\n' "${RAPIDS_CI_IMAGE:-unknown}"
  nvidia-smi -L
  if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
  fi

  # YAML does not permit tab characters for indentation. Catch this explicitly
  # to make dependency-generator failures actionable.
  if LC_ALL=C grep -n $'\t' ./dependencies.yaml; then
    inside_die "dependencies.yaml contains tab characters; replace indentation tabs with spaces"
  fi

  log "Generate conda environment specification"
  printf 'file key: %s\n' "$file_key"
  printf 'matrix:   %s\n' "$matrix"
  rapids-dependency-file-generator \
    --output conda \
    --file-key "$file_key" \
    --matrix "$matrix" \
    | tee "$env_file"
  if [[ ! -s "$env_file" ]]; then
    inside_die "Dependency generator produced an empty environment file"
  fi

  # The generator's py= matrix selector chooses conditional dependencies but
  # does not guarantee that the interpreter itself is constrained. Add Python
  # and pip to the initial environment solve so conda uses the selected version.
  awk -v python_version="$expected_python" '
    /^[[:space:]]*dependencies:[[:space:]]*$/ && !inserted && !pending {
      print
      pending=1
      next
    }
    pending && /^[[:space:]]*($|#)/ {
      print
      next
    }
    pending && /^[[:space:]]*-/ {
      match($0, /^[[:space:]]*/)
      indent=substr($0, RSTART, RLENGTH)
      print indent "- python=" python_version
      print indent "- pip"
      inserted=1
      pending=0
      print
      next
    }
    pending {
      exit 42
    }
    { print }
    END {
      if (!inserted) exit 42
    }
  ' "$env_file" >"$pinned_env_file" ||
    inside_die "Could not add the Python pin to the generated conda environment"
  mv "$pinned_env_file" "$env_file"
  printf 'Pinned initial environment to Python %s with pip.\n' "$expected_python"

  log "Create conda environment: ${env_name}"
  conda config --set channel_priority strict
  if [[ ! -x /opt/conda/bin/mamba ]]; then
    log "Install mamba in the base environment"
    conda install --yes -n base mamba
    hash -r
  fi
  [[ -x /opt/conda/bin/mamba ]] || inside_die "mamba was not installed in the base environment"

  # Keep follow-up installs from replacing packages selected by the ABI-coherent
  # nightly snapshot in dependencies.yaml.
  if command -v rapids-mamba-retry >/dev/null 2>&1; then
    rapids-mamba-retry env create --yes -f "$env_file" -n "$env_name"
    if ! rapids-mamba-retry install --yes --freeze-installed -n "$env_name" "python=${expected_python}" cuda-cccl; then
      printf 'cuda-cccl was unavailable; falling back to the standalone cccl package.\n' >&2
      rapids-mamba-retry install --yes --freeze-installed -n "$env_name" "python=${expected_python}" cccl
    fi
    if ((${#extra_dependencies[@]})); then
      log "Install additional conda dependencies"
      printf 'packages:'
      printf ' %q' "${extra_dependencies[@]}"
      printf '\n'
      rapids-mamba-retry install --yes --freeze-installed -n "$env_name" "${extra_dependencies[@]}"
    fi
  else
    conda env create --yes -f "$env_file" -n "$env_name"
    if ! conda install --yes --freeze-installed -n "$env_name" "python=${expected_python}" cuda-cccl; then
      printf 'cuda-cccl was unavailable; falling back to the standalone cccl package.\n' >&2
      conda install --yes --freeze-installed -n "$env_name" "python=${expected_python}" cccl
    fi
    if ((${#extra_dependencies[@]})); then
      log "Install additional conda dependencies"
      printf 'packages:'
      printf ' %q' "${extra_dependencies[@]}"
      printf '\n'
      conda install --yes --freeze-installed -n "$env_name" "${extra_dependencies[@]}"
    fi
  fi

  # conda activation scripts are not consistently nounset-clean.
  set +u
  conda activate "$env_name"
  set -u

  local actual_python
  actual_python="$(python -c 'import platform; print(platform.python_version())')"
  if [[ -n "$expected_python" && "$actual_python" != "$expected_python".* ]]; then
    inside_die "Dependency matrix requested Python ${expected_python}, but the environment resolved Python ${actual_python}"
  fi

  configure_inside_build_environment
  mkdir -p "$state_dir"
  touch "$state_dir/environment-ready"

  log "Activated build environment"
  printf 'CONDA_PREFIX=%s\n' "$CONDA_PREFIX"
  printf 'PARALLEL_LEVEL=%s\n' "$PARALLEL_LEVEL"
  printf 'RAPIDS_MATRIX_ENTRY=%s\n' "$RAPIDS_MATRIX_ENTRY"
  python --version
  python -m pip --version
  /opt/conda/bin/mamba --version
  cmake --version | head -n 1
  ninja --version

  log "Clean prior build artifacts"
  ./build.sh clean

  log "Build cugraph-gnn"
  if ((${#build_args[@]})); then
    printf 'build.sh arguments:'
    printf ' %q' "${build_args[@]}"
    printf '\n'
    ./build.sh "${build_args[@]}"
  else
    printf 'build.sh arguments: <default full build>\n'

    # Install the native library before building its Python binding.
    ./build.sh libwholegraph
    ./build.sh pylibwholegraph cugraph-pyg
  fi

  log "Basic smoke test"
  nvidia-smi -L

  local expect_libwholegraph=0
  if ((${#explicit_targets[@]} == 0)); then
    expect_libwholegraph=1
    smoke_modules+=(
      "pylibwholegraph"
      "pylibwholegraph.binding.wholememory_binding"
      "cugraph_pyg"
    )
  else
    for arg in "${explicit_targets[@]}"; do
      case "$arg" in
        all)
          expect_libwholegraph=1
          smoke_modules=(
            "pylibwholegraph"
            "pylibwholegraph.binding.wholememory_binding"
            "cugraph_pyg"
          )
          break
          ;;
        libwholegraph)
          expect_libwholegraph=1
          ;;
        pylibwholegraph)
          smoke_modules+=("pylibwholegraph" "pylibwholegraph.binding.wholememory_binding")
          ;;
        cugraph-pyg)
          smoke_modules+=("cugraph_pyg")
          ;;
      esac
    done
  fi

  # The default dependency set is also the interactive development
  # environment. Verify its principal RAPIDS and GNN runtime dependencies,
  # not only the packages built from this checkout.
  if [[ "$file_key" == "all" ]]; then
    smoke_modules+=(
      "cupy"
      "cudf"
      "cugraph"
      "cuml"
      "torch"
      "torch_geometric"
    )
  fi

  if ((expect_libwholegraph)) && [[ ! -f "$CONDA_PREFIX/lib/libwholegraph.so" ]]; then
    inside_die "libwholegraph.so was not installed into the conda environment"
  fi

  python - "${smoke_modules[@]}" <<'PY'
import importlib
import sys

modules = sys.argv[1:]

for name in modules:
    module = importlib.import_module(name)
    version = getattr(module, "__version__", "<no __version__>")
    print(f"imported {name}: {version}")

if "cupy" in modules:
    import cupy

    if cupy.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("CuPy did not detect a CUDA device")
    value = cupy.arange(4).sum()
    if int(value) != 6:
        raise RuntimeError(f"CuPy GPU smoke test returned {value}, expected 6")
    print("CuPy GPU allocation and reduction passed")

if "torch" in modules:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch did not detect a CUDA device")
    value = torch.arange(4, device="cuda").sum().item()
    if value != 6:
        raise RuntimeError(f"PyTorch GPU smoke test returned {value}, expected 6")
    print(f"PyTorch CUDA allocation passed ({torch.cuda.get_device_name(0)})")

print(f"basic import smoke test passed ({len(modules)} Python modules)")
PY

  touch "$state_dir/build-complete"
  log "Build and smoke test passed"
  if [[ "${KEEP_SHELL:-1}" == "1" ]]; then
    local shell_rc=/tmp/rapids-smoke-shell.bashrc
    printf 'Opening an interactive shell with the conda environment active.\n'
    printf 'Exit the shell to stop the named container. Build artifacts remain in the mounted checkout.\n'
    prepare_inside_shell_rc "$shell_rc"
    exec bash --noprofile --rcfile "$shell_rc" -i
  fi
}

host_main() {
  local repo_dir=$PWD
  local dependency_file=""
  local image=$RAPIDS_SMOKE_DEFAULT_IMAGE
  local file_key=$RAPIDS_SMOKE_DEFAULT_FILE_KEY
  local matrix=$RAPIDS_SMOKE_DEFAULT_MATRIX
  local matrix_explicit=0
  local env_name=$RAPIDS_SMOKE_DEFAULT_ENV_NAME
  local container_name=$RAPIDS_SMOKE_DEFAULT_CONTAINER_NAME
  local pull_image=1
  local keep_shell=1
  local extra_dependencies_csv=""
  local appl_dataset_dir=""
  local cuda_root=""
  local nsys_root=""
  local -a build_args=()

  while (($#)); do
    case "$1" in
      -d|--dependencies)
        (($# >= 2)) || die "$1 requires a value"
        dependency_file=$2
        shift 2
        ;;
      -r|--repo)
        (($# >= 2)) || die "$1 requires a value"
        repo_dir=$2
        shift 2
        ;;
      -i|--image)
        (($# >= 2)) || die "$1 requires a value"
        image=$2
        shift 2
        ;;
      --container-name)
        (($# >= 2)) || die "$1 requires a value"
        container_name=$2
        shift 2
        ;;
      -k|--file-key)
        (($# >= 2)) || die "$1 requires a value"
        file_key=$2
        shift 2
        ;;
      -m|--matrix)
        (($# >= 2)) || die "$1 requires a value"
        matrix=$2
        matrix_explicit=1
        shift 2
        ;;
      -n|--env-name)
        (($# >= 2)) || die "$1 requires a value"
        env_name=$2
        shift 2
        ;;
      --build-arg)
        (($# >= 2)) || die "$1 requires a value"
        build_args+=("$2")
        shift 2
        ;;
      -a|--appl-dataset-dir)
        (($# >= 2)) || die "$1 requires a value"
        appl_dataset_dir=$2
        shift 2
        ;;
      --appl-dataset-dir=*)
        appl_dataset_dir=${1#*=}
        shift
        ;;
      --extra-dependencies|--extra-deps)
        (($# >= 2)) || die "$1 requires a value"
        [[ -n "$2" ]] || die "$1 requires a non-empty value"
        [[ "$2" != *$'\n'* && "$2" != ,* && "$2" != *, && "$2" != *,,* ]] ||
          die "$1 must be a comma-separated list of non-empty package specs"
        if [[ -n "$extra_dependencies_csv" ]]; then
          extra_dependencies_csv+=","
        fi
        extra_dependencies_csv+=$2
        shift 2
        ;;
      --cuda-root)
        (($# >= 2)) || die "$1 requires a value"
        cuda_root=$2
        shift 2
        ;;
      --nsys-root)
        (($# >= 2)) || die "$1 requires a value"
        nsys_root=$2
        shift 2
        ;;
      --clean)
        # Retained for compatibility. Cleaning is now unconditional.
        shift
        ;;
      --no-pull)
        pull_image=0
        shift
        ;;
      --no-shell)
        keep_shell=0
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      --)
        shift
        build_args+=("$@")
        break
        ;;
      *)
        die "Unknown argument: $1"
        ;;
    esac
  done

  [[ -n "$dependency_file" ]] || die "--dependencies is required"
  [[ -n "$appl_dataset_dir" ]] || die "--appl-dataset-dir is required"

  # Keep dependency generation aligned with the selected image.
  if [[ "$image" =~ cuda([0-9]+\.[0-9]+)\.[0-9]+.*-py([0-9]+\.[0-9]+) ]]; then
    local image_cuda=${BASH_REMATCH[1]}
    local image_python=${BASH_REMATCH[2]}
    if ((matrix_explicit == 0)); then
      matrix="cuda=${image_cuda};arch=aarch64;py=${image_python};require_gpu=true"
    fi
  fi

  # Match RAPIDS test environments: request GPU PyTorch unless the caller
  # explicitly selected a PyTorch policy. Without this selector, the
  # dependency generator intentionally emits no PyTorch package.
  if [[ ";${matrix};" != *";require_gpu="* && ";${matrix};" != *";no_pytorch="* ]]; then
    matrix="${matrix};require_gpu=true"
  fi

  require_command docker
  require_command realpath

  repo_dir=$(realpath -e "$repo_dir")
  dependency_file=$(realpath -e "$dependency_file")
  [[ -d "$appl_dataset_dir" ]] || die "Dataset directory does not exist: $appl_dataset_dir"
  appl_dataset_dir=$(realpath -e "$appl_dataset_dir")
  local script_path
  script_path=$(realpath -e "${BASH_SOURCE[0]}")

  [[ -d "$repo_dir" ]] || die "Repository directory does not exist: $repo_dir"
  [[ -f "$repo_dir/build.sh" ]] || die "Not a cugraph-gnn checkout (missing build.sh): $repo_dir"
  [[ -f "$dependency_file" ]] || die "Dependency file does not exist: $dependency_file"
  [[ -r "$dependency_file" ]] || die "Dependency file is not readable: $dependency_file"
  [[ -t 0 && -t 1 ]] || die "This launcher requires an interactive terminal"

  local host_arch
  host_arch=$(uname -m)
  case "$host_arch" in
    aarch64|arm64) ;;
    *) die "This script must run natively on an ARM64 host; detected: $host_arch" ;;
  esac

  if [[ -n "$cuda_root" ]]; then
    cuda_root=$(realpath -e "$cuda_root")
  elif [[ -e /usr/local/cuda ]]; then
    cuda_root=$(realpath -e /usr/local/cuda)
  else
    local -a cuda_roots=()
    mapfile -t cuda_roots < <(compgen -G '/usr/local/cuda-[0-9]*' | sort -V)
    ((${#cuda_roots[@]} > 0)) ||
      die "Unable to find a host CUDA toolkit. Pass --cuda-root DIR."
    cuda_root=$(realpath -e "${cuda_roots[-1]}")
  fi
  [[ -d "$cuda_root" ]] || die "CUDA root is not a directory: $cuda_root"
  [[ -x "$cuda_root/bin/nvcc" ]] || die "CUDA compiler does not exist: $cuda_root/bin/nvcc"

  if [[ -n "$nsys_root" ]]; then
    nsys_root=$(realpath -e "$nsys_root")
  else
    local nsys_command=""
    local resolved_nsys=""
    local candidate_nsys_root=""
    nsys_command=$(command -v nsys || true)
    if [[ -n "$nsys_command" ]]; then
      resolved_nsys=$(realpath -e "$nsys_command")
      candidate_nsys_root=$(dirname "$(dirname "$resolved_nsys")")
      if [[ -x "$candidate_nsys_root/bin/nsys" ]]; then
        nsys_root=$candidate_nsys_root
      fi
    fi

    if [[ -z "$nsys_root" ]]; then
      local -a nsys_roots=()
      mapfile -t nsys_roots < <(compgen -G '/opt/nvidia/nsight-systems/*' | sort -V)
      local index
      for ((index = ${#nsys_roots[@]} - 1; index >= 0; index--)); do
        if [[ -x "${nsys_roots[index]}/bin/nsys" ]]; then
          nsys_root=$(realpath -e "${nsys_roots[index]}")
          break
        fi
      done
    fi

    if [[ -z "$nsys_root" && -x "$cuda_root/bin/nsys" ]]; then
      resolved_nsys=$(realpath -e "$cuda_root/bin/nsys")
      candidate_nsys_root=$(dirname "$(dirname "$resolved_nsys")")
      if [[ -x "$candidate_nsys_root/bin/nsys" ]]; then
        nsys_root=$candidate_nsys_root
      fi
    fi
  fi
  [[ -n "$nsys_root" ]] ||
    die "Unable to find Nsight Systems. Pass --nsys-root DIR."
  [[ -x "$nsys_root/bin/nsys" ]] ||
    die "Nsight Systems executable does not exist: $nsys_root/bin/nsys"
  local nsys_bin="$nsys_root/bin/nsys"

  docker info >/dev/null 2>&1 || die "Cannot communicate with the Docker daemon"

  local -a required_scada_paths=(
    /tmp/nvidia-mps
    /tmp/nvidia-log
    /var/run/scada
    /usr/lib/cmake/scada-swap-client
    /usr/lib/cmake/scada-swap-common
    /usr/include/scada
    /usr/include/gdakis
    /usr/include/psa
    /usr/lib/libgdakis-umem.a
    /usr/lib/libscada-core.a
    "$cuda_root"
    "$nsys_root"
    "$nsys_bin"
  )

  local required_path
  for required_path in "${required_scada_paths[@]}"; do
    [[ -e "$required_path" ]] || die "Required SCADA bind-mount source does not exist: $required_path"
  done

  if docker container inspect "$container_name" >/dev/null 2>&1; then
    die "Container '$container_name' already exists. Use 'docker start -ai $container_name' to re-enter it or 'docker rm $container_name' before launching a new build."
  fi

  local host_platform=linux/arm64
  if ((pull_image)); then
    log "Pull RAPIDS CI image"
    docker pull --platform "$host_platform" "$image"
  fi

  local -a docker_args=(
    -it
    --name "$container_name"
    --platform "$host_platform"
    --gpus all
    --network host
    --ipc host
    --privileged
    --shm-size 64g
    --ulimit memlock=-1
    --ulimit stack=67108864
    --volume /tmp/nvidia-mps:/mps
    --volume /tmp/nvidia-log:/log
    --volume /var/run/scada:/var/run/scada
    --volume "${repo_dir}:/workspace"
    --volume "${dependency_file}:/workspace/dependencies.yaml:ro"
    --volume /usr/lib/cmake/scada-swap-client:/usr/lib/cmake/scada-swap-client:ro
    --volume /usr/lib/cmake/scada-swap-common:/usr/lib/cmake/scada-swap-common:ro
    --volume /usr/include/scada:/usr/include/scada:ro
    --volume /usr/include/gdakis:/usr/include/gdakis:ro
    --volume /usr/include/psa:/usr/include/psa:ro
    --volume /usr/lib/libgdakis-umem.a:/usr/lib/libgdakis-umem.a:ro
    --volume /usr/lib/libscada-core.a:/usr/lib/libscada-core.a:ro
    --volume "${cuda_root}:${cuda_root}:ro"
    --volume "${appl_dataset_dir}:/datasets"
    --mount "type=bind,src=${script_path},dst=/opt/run_rapids_ci_arm64.sh,readonly"
    --env "KEEP_SHELL=${keep_shell}"
    --env "RAPIDS_CI_IMAGE=${image}"
    --env "RAPIDS_CI_CONTAINER_NAME=${container_name}"
    --env "RAPIDS_FILE_KEY=${file_key}"
    --env "RAPIDS_MATRIX=${matrix}"
    --env "RAPIDS_ENV_NAME=${env_name}"
    --env "RAPIDS_CUDA_ROOT=${cuda_root}"
    --env "RAPIDS_EXTRA_DEPENDENCIES=${extra_dependencies_csv}"
    --env "WHOLEGRAPH_SCADA_NVRTC=1"
    --env "NSYS_BIN=${nsys_bin}"
  )

  if [[ "$nsys_root" != "$cuda_root" ]]; then
    docker_args+=(--volume "${nsys_root}:${nsys_root}:ro")
  fi

  # Forward common proxy settings by name, without copying their values into
  # this process's argument list.
  local proxy_var
  for proxy_var in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy; do
    if [[ -n "${!proxy_var:-}" ]]; then
      docker_args+=(--env "$proxy_var")
    fi
  done

  log "Launch interactive build container"
  printf 'repository:   %s\n' "$repo_dir"
  printf 'dependencies: %s\n' "$dependency_file"
  printf 'image:        %s\n' "$image"
  printf 'container:    %s\n' "$container_name"
  printf 'file key:     %s\n' "$file_key"
  printf 'matrix:       %s\n' "$matrix"
  printf 'extra deps:   %s\n' "${extra_dependencies_csv:-<none>}"
  printf 'CUDA root:    %s\n' "$cuda_root"
  printf 'Nsight root:  %s\n' "$nsys_root"

  docker run "${docker_args[@]}" "$image" \
    /bin/bash /opt/run_rapids_ci_arm64.sh __inside_container "${build_args[@]}"
}

if [[ "${1:-}" == "__inside_container" ]]; then
  shift
  inside_container "$@"
else
  host_main "$@"
fi
