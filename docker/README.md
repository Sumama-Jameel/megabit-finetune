# Docker images

The evaluation harness uses a hardened Docker container by default.

Every real benchmark run must pin an image digest in `configs/eval.yaml`. Use:

```bash
python3 -m mbft.cli benchmarks pin --config configs/eval.yaml
```

The harness adds these controls automatically:

- no network
- non-root user
- read only root filesystem
- all capabilities dropped
- no new privileges
- pids, memory, and CPU limits
- a tmpfs for temporary files
- container kill on timeout

## EvalPlus

The default image is `ganler/evalplus:latest`. Override it in
`configs/eval.yaml` if you mirror it locally.

## LiveCodeBench

Build the local image from the repository root with a pinned commit:

```bash
docker build -f docker/lcb.Dockerfile --build-arg LCB_COMMIT=<commit> -t mbft/lcb:latest .
python3 -m mbft.cli benchmarks pin --config configs/eval.yaml --name livecodebench
```

The image installs a pinned LiveCodeBench commit and this repository, so the
`mbft-local` registry shim is available inside the container.

The container mounts the model read only at `/model` and the output directory
read write at `/workspace`.

Set `benchmarks.livecodebench.model_release_date` before a real run.
