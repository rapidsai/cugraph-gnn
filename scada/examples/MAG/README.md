# Instructions to run SCADA cuGraph-GNN MAG application 

This README contains instructions to run the SCADA-enabled MAG (Microsoft Academic Graph) Link-prediction 
GNN application.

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

## Step 6: Run the MAG Application using SCADA-enabled cugraph-gnn

### Step 6.1: Install the input ogbn dataset

We have provided a processed and partitioned input dataset in a directory, **ogbn_mag_scaled_10_part**. This directory
contains a 10X-scaled ogbn dataset, with each file partitioned into 4 Parquet files. Please install the ogbn_mag_scaled_10_part
directory into the appropriate dataset folder of the SCADA-enabled cugraph-gnn container.

### Step 6.2: Run the example

After the dataset has been installed, please invoke the following instructions to run the 'scada_mag_lp_mnmg.py' 
example within the container.

```bash
cd /workspace
cd scada/examples/MAG
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
./scada_mag_lp_mnmg.py --epochs 1 \
--partition_dir /datasets/ogbn_mag_scaled_10_part
```

**Note:** The application is implemented to work on 1, 2, or 4 GPU, by changing CUDA_VISIBLE_DEVICES, and --nproc_per_node value.
