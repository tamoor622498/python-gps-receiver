# Python GPS Receiver

## Set up the project

From the repo root, fetch the simulator submodule.

```bash
git submodule update --init --recursive
```

To build the development container and open its uv shell:

```bash
docker compose run --build --rm dev
```

Or, with uv installed on your host:

```bash
uv sync --locked
```

Run a script with `uv run python src/serial_acquisition.py`. Add a Python dependency with `uv add PACKAGE_NAME` in either setup. Both use the same `pyproject.toml` and `uv.lock`, with separate virtual environments.

## Generate GPS samples

Inside the container, or on a host with `make` and `gcc` installed:

```bash
cd gps-sdr-sim
make
./gps-sdr-sim -e brdc0010.22n -b 16 -d 10.1
```

The command writes 10 seconds of PlutoSDR-format samples to `gps-sdr-sim/gpssim.bin` as interleaved signed 16-bit little-endian I/Q at 2.6 MS/s.
