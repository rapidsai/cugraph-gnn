## Step 1: Prepare the SCADA host

The authoritative instructions are shipped with the SCADA package:

```text
<SCADA_PACKAGE_DOCS>/INSTALL_AND_SETUP.md
```

Complete the applicable SCADA package instructions before launching the
container. This runbook assumes the **Kernel UNVMe** backend.

### 1.1 System prerequisites

Required:

- NVIDIA datacenter GPU, Hopper or newer
- Dedicated, unmounted NVMe SSD that is not the OS/boot device
- Ubuntu 24.04 recommended
- Kernel and NVIDIA driver supported by the delivered SCADA release
- NVIDIA driver 580 or newer for Kernel UNVMe
- CUDA runtime 13.0 or newer
- CUDA Toolkit 13.0 or newer for source compilation
- `/dev/udmabuf`
- Docker and NVIDIA Container Toolkit
- Above 4G Decoding enabled in BIOS
- Secure Boot disabled when unsigned DKMS modules are used
- PCIe ACS disabled when required for GPU-to-NVMe peer-to-peer DMA

Verify:

```bash
ls -l /dev/udmabuf
nvidia-smi
ldconfig -p | grep libcudart
nvcc --version
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT | grep nvme
docker info
```

> **Warning:** Binding an OS, boot, mounted, or data-bearing NVMe device to
> Kernel UNVMe can cause data loss, corruption, or an unbootable host.

### 1.2 Tested configurations

Consult the delivered SCADA package document for the release-specific QA
matrix. The SCADA 0.6 guide lists:

- x86_64 with RTX 6000 Pro Blackwell Server Edition and Gen 6 NVMe
- x86_64 with H100 and Gen 5 or Gen 6 NVMe
- aarch64 Grace with GH200 and Gen 4 NVMe

The documented matrix uses Ubuntu 24.04, kernel 6.8, CUDA 13.4, and NVIDIA
615 open drivers. The package document remains authoritative for the exact
GB200 or x86 host being configured.

### 1.3 Install system dependencies

Run on the **host**:

```bash
sudo apt update
sudo apt install --no-install-recommends \
  dkms \
  linux-headers-$(uname -r)
```

The host only runs prebuilt SCADA packages for this evaluation. Development
packages such as `cmake`, `build-essential`, and `libboost-dev` are not needed
unless SCADA itself is being compiled on the host.

Configure CUDA if it is not already configured:

```bash
export PATH="${PATH}:/usr/local/cuda/bin"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:/usr/local/cuda/lib64"
```

### 1.4 Kernel UNVMe runtime install

Go to the directory containing the SCADA `.deb` files:

```bash
cd <SCADA_PACKAGE_DIRECTORY>
export DEB_ARCH="$(dpkg --print-architecture)"
```

Install only the runtime packages from one SCADA release:

```bash
sudo apt install --no-install-recommends \
  ./unvme-dkms_*_all.deb \
  ./scada-swap-server_*_"${DEB_ARCH}".deb \
  ./scada-swap-client-examples_*_"${DEB_ARCH}".deb \
  ./scada-tools_*_all.deb
```

Use the exact package set and version documented in:

```text
<SCADA_PACKAGE_DOCS>/INSTALL_AND_SETUP.md
```

Do **not** install Storage Lender packages for this evaluation. Do not mix
packages from different SCADA releases. This runbook uses the Kernel UNVMe
backend only.

### 1.5 Dependencies

Confirm the tools package dependencies:

```bash
sudo apt install --no-install-recommends \
  python3 \
  python3-yaml \
  pciutils \
  procps \
  psmisc \
  util-linux \
  nvme-cli \
  python3-pynvml
```

### 1.6 Configure and start SCADA with `scadactl`

Run on the **host**:

```bash
sudo scadactl inventory
sudo scadactl config init --name my-scada
sudo scadactl config validate my-scada
sudo scadactl apply my-scada --dry-run --commands
sudo scadactl apply my-scada
sudo scadactl status --details
```

`config init` is interactive. Select only dedicated, unmounted NVMe devices
containing no required data. Review the dry-run commands before applying them.

Verify managed domains:

```bash
scadactl domains
```

If setup is unhealthy:

```bash
scadactl doctor --logs
```

### 1.7 Run the client as an unprivileged user

Create a client-access group and add the application user:

```bash
sudo addgroup --system scada-users
sudo usermod -aG scada-users,kvm "$(id -un)"
```

Start a new login session, then verify:

```bash
id
```

The user should belong to `scada-users` and `kvm`. A manually launched server
must use the same group:

```bash
sudo scada-swap-domain --group scada-users <device>...
```

For `scadactl`-managed domains, configure the equivalent group as described in
the delivered SCADA package documentation.

## Step 2: Set host paths and extract the scada-cugraph-gnn release

### 2.1 SCADA package dependencies

Following SCADA packages, scada-swap-client-dev and scada-swap-common-dev, must be installed
prior to installing the scada-cugraph-gnn package.

### 2.2 Installing scada-cugraph-gnn
  
Run on the **host**. Set `RELEASE_TARBALL` and
`SCADA_OBSERVABILITY_HOST` for the delivered packages. Set `DATA_HOST` when
launching the container in Step 4.

```bash
export RELEASE_TARBALL=/path/to/scada-cugraph-gnn.tar.gz
export REPO_HOST=/opt/scada-cugraph-gnn
export CONTAINER_NAME=dev_scada_cugraph_gnn
export SCADA_OBSERVABILITY_HOST=/path/to/scada-observability

sudo mkdir -p "${REPO_HOST}"
sudo tar -xzf "${RELEASE_TARBALL}" \
  -C "${REPO_HOST}" \
  --strip-components=1
sudo chown -R "$(id -u):$(id -g)" "${REPO_HOST}" 

test -f "${REPO_HOST}/dependencies.yaml"
test -f "${REPO_HOST}/scada/scripts/run_rapids_ci_arm64.sh" 
```

The command assumes the tarball has one top-level directory. Check first if
needed:

```bash
tar -tzf "${RELEASE_TARBALL}" | less
``` 
  
If files are stored directly at the tarball root, extract without
`--strip-components=1`.

Do not move `${REPO_HOST}` after launching the container. Docker retains this
host path as the `/workspace` bind mount.


## Step 3: Verify SCADA and MPS services

Run on the **host**.

For four GPUs, verify one SCADA socket per GPU:

```bash
ls -l /var/run/scada/scadad.swap.gpu0.sock
ls -l /var/run/scada/scadad.swap.gpu1.sock
ls -l /var/run/scada/scadad.swap.gpu2.sock
ls -l /var/run/scada/scadad.swap.gpu3.sock
```

Verify the MPS directories and service:

```bash
sudo mkdir -p /tmp/nvidia-mps /tmp/nvidia-log
ls -la /tmp/nvidia-mps
pgrep -a nvidia-cuda-mps-control || true
```

Every data-generation and evaluation command below sets
`CUDA_MPS_PIPE_DIRECTORY=/mps`, which points to the host `/tmp/nvidia-mps`
bind mount. This variable does not start MPS. Use the platform's MPS service
procedure if the daemon is not already running.

## Step 4: Launch and build the container

Choose one architecture.

### 4A. ARM/GB200

The ARM launcher maps user-specified `appl-dataset-dir` to container `/datasets`.

Run on the **host**:

```bash
export DATA_HOST=/path/to/customer-data
mkdir -p "${DATA_HOST}"
cd "${REPO_HOST}/scada/scripts"

sudo ./run_rapids_ci_arm64.sh \
  -r "${REPO_HOST}" \
  -d "${REPO_HOST}/dependencies.yaml" \
  --build-arg --enable-scada \
  --build-arg --enable-scada-observability \
  --appl-dataset-dir "${DATA_HOST}" \
  --container-name "${CONTAINER_NAME}"
```

### 4B. x86

Choose a host data directory:

```bash
export DATA_HOST=/path/to/customer-data
mkdir -p "${DATA_HOST}"
cd "${REPO_HOST}/scada/scripts"

sudo ./run_rapids_ci_x86.sh \
  -r "${REPO_HOST}" \
  -d "${REPO_HOST}/dependencies.yaml" \
  --appl-dataset-dir "${DATA_HOST}" \
  --build-arg --enable-scada\
  --build-arg --enable-scada-observability \
  --container-name "${CONTAINER_NAME}"
```

When the build completes, keep the named container. Re-enter it with:

```bash
sudo docker start -ai "${CONTAINER_NAME}"
```

Do not rerun the build for Python-only application changes. The repository is
mounted at `/workspace`, so edits below `${REPO_HOST}` appear immediately in
the container.

Recompile only after changing C++, CUDA, Cython, compiled extensions,
dependencies, or ABI-sensitive code.

### 4C. Copy the SCADA observability tools into the container

The `--enable-scada-observability` build argument enables the corresponding
instrumentation; it does not copy the Python observability tools. In a second
host terminal, point `SCADA_OBSERVABILITY_HOST` to the installed host
directory that directly contains `run_observability.py` and
`scada_profiler_client.py`:

```bash
test -f "${SCADA_OBSERVABILITY_HOST}/run_observability.py"
test -f "${SCADA_OBSERVABILITY_HOST}/scada_profiler_client.py"

sudo docker cp \
  "${SCADA_OBSERVABILITY_HOST}/." \
  "${CONTAINER_NAME}:/opt/scada-observability"
```

Run this after the launcher has created the named container. `docker cp` works
whether the container is running or stopped.

## Step 5: Validate the container

Run inside the **container**:

```bash
cd /workspace/scada/examples/RecSys

python - <<'PY'
import torch
import torch_geometric
import cugraph_pyg
import pylibwholegraph
import cudf
import pyarrow

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Visible GPUs:", torch.cuda.device_count())
print("PyG:", torch_geometric.__version__)
PY

test -d /datasets
test -d /var/run/scada
test -f /opt/scada-observability/run_observability.py
test -f /opt/scada-observability/scada_profiler_client.py
```
## Step 6: Generate the 1024-dimensional dataset

Run inside the **container**:

```bash
cd /workspace/scada/examples/RecSys

case "$(uname -m)" in
  aarch64|arm64) SYSTEM_LIB_DIR=/usr/lib/aarch64-linux-gnu ;;
  x86_64) SYSTEM_LIB_DIR=/usr/lib/x86_64-linux-gnu ;;
  *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

export WORKSPACE=/datasets/demo_1024
export NUM_GPUS=4
export CUDA_DEVICES=0,1,2,3
export NUM_SHARDS=16

env -u LD_PRELOAD \
  LD_LIBRARY_PATH="${SYSTEM_LIB_DIR}:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64" \
  CUDA_MPS_PIPE_DIRECTORY=/mps \
  CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} \
torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node="${NUM_GPUS}" \
  make_dummy_dataset.py \
    --dataset "${WORKSPACE}" \
    --num-customers 10000 \
    --num-products 5000 \
    --num-train-edges 200000 \
    --num-test-edges 20000 \
    --cust-feat-dim 1024 \
    --prod-feat-dim 1024 \
    --num-shards "${NUM_SHARDS}" \
    --seed 0
```

Expected application data layout:

```text
WORKSPACE/
  dataset/
    metadata.json
    train_edges/*.parquet
    test_edges/*.parquet
    customer_features/*.parquet
    product_features/*.parquet
```


Verify:

```bash
python -m json.tool "${WORKSPACE}/dataset/metadata.json"
ls "${WORKSPACE}/dataset/train_edges"
ls "${WORKSPACE}/dataset/test_edges"
ls "${WORKSPACE}/dataset/customer_features"
ls "${WORKSPACE}/dataset/product_features"
```

The small node and edge counts above are for a functional test. Increase them
for scale experiments, but keep both feature dimensions at 1024.

Dataset generation requires an empty `${WORKSPACE}/dataset` directory. If it
already contains data, the generator fails on every rank before writing any
shards. Choose a new `WORKSPACE` when generating a different dataset; existing
files are preserved.

The generator runs on CPUs and assigns individual Parquet files to workers.
Its feature writer defaults to 64 MiB of uncompressed data per row group and
uses Snappy with dictionary encoding disabled. Use `--feature-row-group-mib`
to tune conversion memory, `--feature-dictionary` to compare encoding choices,
and `--profile` to print timings and peak RSS for each worker. See the
[data generation report](DATA_GENERATION_REPORT.md) for implementation details
and benchmark results.

Training neighborhoods contain training edges only. Validation samples those
same training neighborhoods around explicit test customer–product pairs and
prints `Held-out link BCE`. This is a separate link prediction metric, so its
value is not directly comparable to the combined link/contrastive training loss
or the previous validation output. Input train and test splits should contain
disjoint customer–product pairs; the example does not deduplicate overlapping
pairs in supplied datasets.

`--max-test-iter` limits each rank to that many validation batches. Each selected
test edge contributes once to the global edge-weighted mean. Partial batches
are retained; workers with fewer edges use zero-weight padding to keep
distributed calls aligned. Globally empty training or test splits are errors.
Workers with no input shards draw training seeds from the global training
matrix and receive their share of held-out evaluation edges.

The encoder defaults to `--layer-aggregation last`, which uses the final
normalized GNN layer for customer and product embeddings. Use
`--layer-aggregation jk-concat` to concatenate the outputs of all GNN layers
for comparison or to load weights trained with the previous encoder. For
multiple GNN layers, the two modes have different projection input widths.

Training normally gathers shared features once for each pair of independently
sampled views. Use `--separate-view-features` to compare the original per-view
gathers. Enable `--cuda-timing` for detailed event measurements reported at
epoch boundaries. The default run reports training steps per second and loss
metrics at the end of each epoch. Validation scores held-out links directly
from the encoder output.

Feature population can decode the next shard on a separate stream while the
current shard scatters. This allows up to two staged shards per rank. Use
`--serial-feature-loading` when GPU memory is tight or for a comparison run.
The cuDF fallback decoder uses serial loading.

CPU-only regression checks can run without the GPU dependencies:

```bash
python3 -m unittest discover -s scada/examples/RecSys/tests -v
```

Run this command from the repository root. These checks cover partitioning,
dataset preservation, loader setup, and validation aggregation using protocol
doubles. They do not replace a multi-GPU application run. For a small GPU smoke
test, generate a fresh dataset with two shards, seven test edges, 32 products,
and 64 customers; run four workers with batch size 64 and two training
iterations. This exercises workers without shards, partial validation batches,
and zero-weight padding.

Note: For examples listed in this README, users can change the number of GPUs being used by assigning CUDA_VISIBLE_DEVICES to the selected host GPU IDs
and then setting the --nproc-per-node to the number of selected GPUs, using one process per GPU. Currently, all applications run only on one node (--nnodes=1). For example, when using only two GPUs: 0 and 2: set CUDA_VISIBLE_DEVICES=0,2; --nproc-per-node=2; and --nnodes=1.

## Step 7: Run SCADA RecSys Example 

Run inside the **container**:

```bash
cd /workspace/scada/examples/RecSys

case "$(uname -m)" in
  aarch64|arm64) SYSTEM_LIB_DIR=/usr/lib/aarch64-linux-gnu ;;
  x86_64) SYSTEM_LIB_DIR=/usr/lib/x86_64-linux-gnu ;;
  *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

export WORKSPACE=/datasets/demo_1024
export NUM_GPUS=4
export CUDA_DEVICES=0,1,2,3
export RUN_DIR=/datasets/results/scada_group_1024_plain
mkdir -p "${RUN_DIR}"

env -u LD_PRELOAD \
LD_LIBRARY_PATH="${SYSTEM_LIB_DIR}:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64" \
CUDA_MPS_PIPE_DIRECTORY=/mps \
CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} \
WHOLEGRAPH_SCADA_GROUP_GATHER_MODE=auto \
WHOLEGRAPH_SCADA_GROUP_BLOCK_SIZE=1024 \
WHOLEGRAPH_SCADA_GROUP_GRID_MODE=all \
WHOLEGRAPH_SCADA_GROUP_TILE_SIZE=4 \
torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node="${NUM_GPUS}" \
  scada_recsys_fp32.py \
    --dataset "${WORKSPACE}" \
    --epochs 1 \
    --batchsize 1024 \
    --max-train-iter 100 \
    --max-test-iter 50 \
    --nchannels 128 \
    --no-round-robin-load \
    --feature-storage-location nvme \
    --scada-access-mode group \
  2>&1 | tee "${RUN_DIR}/launcher.log"
```

Result:

```text
/datasets/results/scada_group_1024_plain/launcher.log
```

## Step 8: Run SCADA RecSys Example with MPS (Required for performance)

Run inside the **container**:

```bash
cd /workspace/scada/examples/RecSys

case "$(uname -m)" in
  aarch64|arm64)
    SYSTEM_LIB_DIR=/usr/lib/aarch64-linux-gnu
    ;;
  x86_64)
    SYSTEM_LIB_DIR=/usr/lib/x86_64-linux-gnu
    ;;
  *)
    echo "Unsupported architecture: $(uname -m)" >&2
    exit 1
    ;;
esac

export WORKSPACE=/datasets/demo_1024
export NUM_GPUS=4
export CUDA_DEVICES=0,1,2,3
export RUN_DIR=/datasets/results/scada_group_1024_mps
mkdir -p "${RUN_DIR}" 

env -u LD_PRELOAD \
  LD_LIBRARY_PATH="${SYSTEM_LIB_DIR}:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64" \
  CUDA_MPS_PIPE_DIRECTORY=/mps \
  CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} \
  PYTHONUNBUFFERED=1 \
  torchrun \
    --nnodes=1 \
    --nproc-per-node=${NUM_GPUS} \
    --master_port=29555 \
    scada_recsys_fp32.py \
      --dataset "${WORKSPACE}" \
      --epochs 1 \
      --batchsize 1024 \
      --max-train-iter 100 \
      --max-test-iter 50 \
      --nchannels 128 \
      --no-round-robin-load \
      --feature-storage-location nvme \
      --scada-access-mode group \
  2>&1 | tee "${RUN_DIR}/launcher.log"
```

Results:

```text
/datasets/results/scada_group_1024_mps/
  launcher.log
```

List every generated file:

```bash
find "${RUN_DIR}" -maxdepth 3 -type f -print | sort
```

## Step 9: Run the RecSys example with unified-memory 

Run inside the **container**:

```bash
cd /workspace/scada/examples/RecSys

case "$(uname -m)" in
  aarch64|arm64) SYSTEM_LIB_DIR=/usr/lib/aarch64-linux-gnu ;;
  x86_64) SYSTEM_LIB_DIR=/usr/lib/x86_64-linux-gnu ;;
  *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

export WORKSPACE=/datasets/demo_1024
export NUM_GPUS=4
export CUDA_DEVICES=0,1,2,3
export RUN_DIR=/datasets/results/unified_1024_plain
mkdir -p "${RUN_DIR}"

env -u LD_PRELOAD \
LD_LIBRARY_PATH="${SYSTEM_LIB_DIR}:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64" \
CUDA_MPS_PIPE_DIRECTORY=/mps \
CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} \
torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=${NUM_GPUS} \
  scada_recsys_fp32.py \
    --dataset "${WORKSPACE}" \
    --epochs 1 \
    --batchsize 1024 \
    --max-train-iter 100 \
    --max-test-iter 50 \
    --nchannels 128 \
    --no-round-robin-load \
    --feature-storage-location unified \
  2>&1 | tee "${RUN_DIR}/launcher.log"
```

Result:

```text
/datasets/results/unified_1024_plain/launcher.log
```

## Step 10: Modify Python experiments without rebuilding

The repository is mounted at `/workspace`. Edit these files on the host and
rerun immediately:

```text
scada/examples/RecSys/scada_recsys_fp32.py
scada/examples/RecSys/performance_timing.py
```

No recompilation is needed for Python-only changes.

Recompile after changing C++, CUDA, Cython, compiled extensions, dependencies,
or ABI-sensitive code.

## Step 11: Troubleshoot

### Missing SCADA socket

Run on the host:

```bash
sudo scadactl status --details
scadactl domains
ls -l /var/run/scada/scadad.swap.gpu*.sock
```

### SCADA group API rejects the row width

Regenerate both feature types with:

```text
--cust-feat-dim 1024
--prod-feat-dim 1024
```

### Missing data

Inside the container:

```bash
test -f /datasets/demo_1024/dataset/metadata.json
find /datasets/demo_1024/dataset -maxdepth 2 -type f | sort
```

### MPS client does not connect

On the host:

```bash
ls -la /tmp/nvidia-mps
pgrep -a nvidia-cuda-mps-control
```

Inside the container:

```bash
ls -la /mps
```


