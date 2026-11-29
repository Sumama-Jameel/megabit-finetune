FROM python:3.10-slim

ARG LCB_COMMIT=
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN test -n "$LCB_COMMIT" || (echo "LCB_COMMIT build arg is required" && exit 1)

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install "git+https://github.com/LiveCodeBench/LiveCodeBench.git@${LCB_COMMIT}"
COPY . /opt/mbft
RUN pip install /opt/mbft

WORKDIR /workspace
CMD ["python", "-m", "mbft.benchmarks.lcb_runner_shim"]
