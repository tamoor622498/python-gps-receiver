FROM ubuntu:24.04

COPY --from=ghcr.io/astral-sh/uv:0.10.12 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates clinfo git ocl-icd-libopencl1 \
        python3 util-linux \
    && rm -rf /var/lib/apt/lists/*

ENV UV_PROJECT_ENVIRONMENT=/workspace/.venv-docker \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
ENV PATH="/workspace/.venv-docker/bin:$PATH"

COPY docker-entrypoint.sh /usr/local/bin/gps-dev-entrypoint
WORKDIR /workspace
ENTRYPOINT ["/bin/sh", "/usr/local/bin/gps-dev-entrypoint"]
