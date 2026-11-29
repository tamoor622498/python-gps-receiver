# Python GPS Receiver

## Set up the project

From the repo root, fetch the simulator submodule.

```bash
git submodule update --init --recursive
```

### Docker with an NVIDIA GPU

On the host, run `nvidia-smi` and confirm that it lists your GPU. Install the NVIDIA Container Toolkit using [NVIDIA's installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). For a standard Linux Docker installation, configure the runtime and restart Docker.

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

From the repo root, build the development image and check that OpenCL sees the NVIDIA GPU inside the container.

```bash
docker compose run --build --rm dev clinfo -l
```

Open the development shell with the following command.

```bash
docker compose run --rm dev
```

If your account gets a permission error on the Docker socket, run the Compose commands with `sudo`. The container defaults to UID and GID 1000. If yours differ, set `DEV_UID` and `DEV_GID` to the values from `id -u` and `id -g` when invoking Compose.

The GPU is available for OpenCL development. The current acquisition script runs on the CPU.

### Local setup with uv

With uv and Python 3.12 or newer available, install the locked dependencies from the repo root.

```bash
uv sync --locked
```

Add a Python dependency with `uv add PACKAGE_NAME` in either setup. Both use the same `pyproject.toml` and `uv.lock`, with separate virtual environments.

## Generate GPS samples

Inside the container, or on a host with `make` and `gcc` installed:

```bash
cd gps-sdr-sim
make
./gps-sdr-sim -e brdc0010.22n -b 16 -d 10.1 -o gpssim-2026-11-27.bin
cd ..
```

The output is interleaved signed 16-bit little-endian I/Q at 2.6 MS/s. The filename matches the acquisition script's input path. From the repo root, run acquisition to print detected PRNs and save their correlation plots under `code_search/`.

```bash
uv run python src/serial_acquisition.py
```
