# SCADA build and run launchers

The launchers in `main-cugraph-gnn/scada/scripts/` build and install cuGraph-GNN from the mounted source checkout inside a RAPIDS CI Conda container. They prepare the Python and CUDA build environment, run a basic smoke test, and retain the named container for interactive use. The SCADA and MPS services run on the host. MAG and RecSys workloads run as separate commands inside the prepared container. [MAG runbook](../examples/MAG/README.md) · [RecSys runbook](../examples/RecSys/README.md)

This report covers the current working-tree versions of the launchers and their tests in the `scada-cugraph-gnn` checkout at `f0cc8e5`. [SCADA file inventory](../SCADA_FILE_INVENTORY.md)

## Launcher selection and defaults

| File | Native host architecture | Docker platform | Default dependency matrix |
| --- | --- | --- | --- |
| [run_rapids_ci_arm64.sh](run_rapids_ci_arm64.sh) | `aarch64` or `arm64` | `linux/arm64` | `cuda=13.3;arch=aarch64;py=3.14;require_gpu=true` |
| [run_rapids_ci_x86.sh](run_rapids_ci_x86.sh) | `x86_64` or `x86` | `linux/amd64` | `cuda=13.3;arch=x86_64;py=3.14;require_gpu=true` |

The launchers share the same build and run flow. They use the architecture-specific platform for both `docker pull` and `docker run`. Both default to `rapidsai/ci-conda:27.02-cuda13.3.0-ubuntu26.04-py3.14`, the `all` dependency set, the `cugraph_gnn_build` Conda environment, and the `wm_dev_scada_cugraph_gnn` container name. Both `--help` messages still display `26.10` in the image tag. The executable defaults use `27.02`. [ARM64 launcher](run_rapids_ci_arm64.sh) · [x86 launcher](run_rapids_ci_x86.sh)

## Host prerequisites and container mounts

Run the launcher from an interactive terminal on the corresponding Linux GPU host. It requires access to the Docker daemon, NVIDIA GPU support in Docker, a readable dependency YAML, a checkout containing `build.sh`, and an existing dataset directory. It also requires the host CUDA compiler and Nsight Systems. CUDA discovery uses `/usr/local/cuda` or a versioned `/usr/local/cuda-*` directory. Nsight discovery checks `PATH`, installations under `/opt/nvidia/nsight-systems/`, and the selected CUDA toolkit. Both can be overridden explicitly. [Host checks and tool discovery](run_rapids_ci_arm64.sh#L624)

| Host source | Container path and purpose |
| --- | --- |
| Source checkout | `/workspace`, mounted read/write so the build writes artifacts to the checkout. Python source edits are visible to the retained container. |
| Selected dependency YAML | `/workspace/dependencies.yaml`, mounted read-only over the checkout's dependency file. |
| Dataset directory | `/datasets`, mounted read/write for input data and application output. |
| `/var/run/scada` | `/var/run/scada`, exposing the existing SCADA sockets. |
| `/tmp/nvidia-mps` and `/tmp/nvidia-log` | `/mps` and `/log`, exposing the host MPS paths used by the application runbooks. |
| SCADA CMake packages, headers, and static archives | Read-only at their host paths. The launchers require `/usr/lib/cmake/scada-swap-client`, `/usr/lib/cmake/scada-swap-common`, the `scada`, `gdakis`, and `psa` include directories under `/usr/include`, and `libgdakis-umem.a` and `libscada-core.a` under `/usr/lib`. |
| CUDA toolkit and Nsight Systems roots | Read-only at their host paths. The launcher configures CUDA build variables and exposes the Nsight executable through `NSYS_BIN`. |
| Launcher script | Read-only under `/opt`, where the container invokes it using its internal `__inside_container` entry point. |

The launchers request all GPUs and use privileged mode, host networking, and host IPC. They check that the required SCADA mount sources exist. Host service setup and verification, including checking per-GPU SCADA sockets and MPS status, are documented in the example runbooks. [Docker arguments](run_rapids_ci_arm64.sh#L723) · [Host service setup](../examples/RecSys/README.md#step-3-verify-scada-and-mps-services)

## Command-line options

| Option | Effect |
| --- | --- |
| `-d`, `--dependencies FILE` | Required. Selects the YAML for the RAPIDS dependency generator. |
| `-a`, `--appl-dataset-dir DIR` | Required. Mounts the dataset directory at `/datasets`. The long form also accepts `--appl-dataset-dir=DIR`. Quote paths containing spaces. |
| `-r`, `--repo DIR` | Selects the source checkout. Defaults to the caller's current directory. |
| `-i`, `--image IMAGE` | Overrides the RAPIDS CI Conda image. Matching image tags supply CUDA and Python versions for the default matrix. |
| `-k`, `--file-key KEY` | Selects the dependency file key. Defaults to `all`. |
| `-m`, `--matrix MATRIX` | Supplies a semicolon-separated dependency matrix with a `py=` selector. The launcher adds `require_gpu=true` if both `require_gpu=` and `no_pytorch=` are absent. |
| `-n`, `--env-name NAME` | Sets the Conda environment name. |
| `--container-name NAME` | Sets the retained Docker container name. A fresh launch requires an unused name. |
| `--build-arg ARG` | Forwards one token to `build.sh`. Repeat for multiple arguments. Tokens after `--` are also forwarded. |
| `--extra-dependencies SPECS` | Adds comma-separated Conda package specs. The option is repeatable and has alias `--extra-deps`. |
| `--cuda-root DIR`, `--nsys-root DIR` | Override host tool discovery. |
| `--no-pull` | Skips the explicit `docker pull` step. |
| `--no-shell` | Exits after the first successful smoke test and suppresses the diagnostic shell on build error. The launcher still requires an interactive terminal. |
| `--clean` | Compatibility option. Every fresh build runs `./build.sh clean` against the mounted checkout. |
| `-h`, `--help` | Prints launcher usage. |

[Option parsing](run_rapids_ci_arm64.sh#L507) · [Native build targets and flags](../../build.sh#L24)

## Build and smoke-test sequence

1. **Create the container.** The host entry point validates inputs and mount sources, checks the architecture and container name, and starts the selected image. The same script takes over inside `/workspace`. [Host entry point](run_rapids_ci_arm64.sh#L507)
2. **Prepare dependencies.** On first start, the container ensures `libcap2` is available for Nsight Systems and installs `linux-libc-dev` for the build. It rejects tabs in the mounted dependency YAML, generates a Conda environment specification, and pins Python and pip in the initial solve. It installs CCCL and any additional requested packages with `--freeze-installed`. [Environment setup](run_rapids_ci_arm64.sh#L251)
3. **Activate and build.** The launcher validates the resolved Python version, sets the install prefix to the Conda environment, defaults CMake to Ninja, and sets `CUDA_HOME`, `CUDACXX`, and related variables to the mounted host toolkit. It records `environment-ready`, cleans the mounted checkout's build artifacts, and runs `build.sh`. With an empty forwarded argument list, it builds `libwholegraph` first and then `pylibwholegraph` and `cugraph-pyg`. With forwarded arguments, it runs a single `build.sh` command using those arguments. [Activation and build](run_rapids_ci_arm64.sh#L369)
4. **Run smoke checks.** The launcher lists visible GPUs with `nvidia-smi`, checks for `libwholegraph.so` when expected, and imports the Python packages corresponding to the requested build targets. The `all` dependency set adds checks for `cupy`, `cudf`, `pylibcugraph`, `torch`, and `torch_geometric`. CuPy and PyTorch each allocate a CUDA array and check that its reduction returns `6`. For the default build, the import check includes `pylibwholegraph`, its compiled WholeMemory binding, and `cugraph_pyg`. [Smoke-test implementation](run_rapids_ci_arm64.sh#L411)
5. **Retain the environment.** After the smoke checks pass, the launcher records `build-complete`. It opens a shell with the build environment active unless `--no-shell` was supplied. The named container and mounted build artifacts remain available after exit. [Completion and shell](run_rapids_ci_arm64.sh#L496)

The launcher sets `WHOLEGRAPH_SCADA_NVRTC=1` in the container and appends `scada_nvrtc=true` for dependency generation. The native SCADA build itself is selected by forwarding `--build-arg --enable-scada`, which sets `BUILD_WITH_SCADA=ON` and enables NVRTC in `build.sh`. Forward `--build-arg --enable-scada-observability` as well when the build needs SCADA initialization and ingestion logs or sampled gather/scatter metrics. The default smoke imports `pylibcugraph`, the package declared by the default dependency set. This addresses the earlier missing `cugraph` import. [Dependency selection](run_rapids_ci_arm64.sh#L172) · [SCADA build flags](../../build.sh#L163) · [Smoke imports](run_rapids_ci_arm64.sh#L447)

## Launch and re-enter a SCADA container

Example from the repository root on an ARM64 GPU host. Set `/path/to/datasets` to an existing host directory. For x86, use `run_rapids_ci_x86.sh` and a suitable container name. The documented host setup must already be complete. [Host and launch procedure](../examples/RecSys/README.md#step-4-launch-and-build-the-container)

```bash
sudo ./scada/scripts/run_rapids_ci_arm64.sh \
  --repo "$PWD" \
  --dependencies "$PWD/dependencies.yaml" \
  --appl-dataset-dir /path/to/datasets \
  --container-name scada-arm64 \
  --build-arg --enable-scada
```

After exiting the shell, re-enter the retained container with `sudo docker start -ai scada-arm64`. The launcher reads its markers from `/var/lib/rapids-smoke`. If `environment-ready` exists, it reactivates the environment and restores the CUDA settings without rerunning dependency generation, cleanup, or the build. [Restart path](run_rapids_ci_arm64.sh#L235)

| Previous run | What restart does |
| --- | --- |
| Build and smoke tests passed | With the default shell setting, opens the configured shell. With `--no-shell`, returns success. |
| Build or smoke test failed after environment creation | With the default shell setting, reopens the environment for diagnosis. With `--no-shell`, exits with an error because `build-complete` is absent. Restart does not retry the failed build. |
| Setup stopped before `environment-ready` | Enters the initial setup path again. Any partially created environment remains in the retained container. |

On the initial launch, a failure caught by the build's error handler can open a diagnostic shell when shell mode is enabled and a terminal is available. Exiting that shell returns the original failure status. [Error handler](run_rapids_ci_arm64.sh#L146)

Once inside the prepared container, use the MAG or RecSys runbook to select data, set the application environment, and start the workload. The launcher smoke test covers the installed packages and basic CUDA operations. SCADA socket connectivity, NVMe tensor allocation, and distributed gather/scatter payloads require application or NVMe-specific tests. [MAG runbook](../examples/MAG/README.md) · [RecSys runbook](../examples/RecSys/README.md) · [NVMe handle test](../../cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp)

## Verification for this report

- Bash syntax checks passed for both launchers.
- All six tests in `test_launchers.py` passed. They cover accepted dataset arguments and paths with spaces, invalid paths, architecture-specific Docker platform flags, optional image pulls, smoke import selection, and restart behavior after both successful and failed builds. [Mocked launcher tests](tests/test_launchers.py)
- The tests substitute Docker, Conda, the native build, and GPU commands. This report adds no live Docker launch, CUDA build, or SCADA/NVMe runtime result.

```bash
bash -n scada/scripts/run_rapids_ci_arm64.sh
bash -n scada/scripts/run_rapids_ci_x86.sh
python3 -B -m unittest discover -s scada/scripts/tests -v
```
