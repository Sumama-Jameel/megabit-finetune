# Coding benchmarks

The evaluation harness runs two official coding benchmarks against a real
model or a real merged adapter.

Both run in a hardened Docker container by default. The harness refuses to run
if Docker or a pinned image digest is missing. Unsafe local execution is
explicit and recorded.

Install Docker on the benchmark machine. The Python packages live inside the
containers, so a host install is not required for Docker mode.

## Pin the images

```bash
python3 -m mbft.cli benchmarks pin --config configs/eval.yaml
```

Copy the printed `image_digest` values into `configs/eval.yaml`. Real
benchmarks do not accept an empty digest.

## EvalPlus

EvalPlus is the official HumanEval plus extension. Inside Docker the harness
calls its CLI with the model mounted read only:

```bash
python3 -m evalplus.evaluate --model /model --dataset humaneval --backend hf --greedy --force-base-prompt
```

The report records `pass@1` for the base tests and the plus tests. If the raw
output has metrics but no task results, the count is marked derived and no
fake pass count is created.

EvalPlus loads a plain Hugging Face model. It does not load PEFT adapters. The
`eval` command merges the adapter first, then passes the merged model path to
EvalPlus.

### Published baseline metric

The default EvalPlus suite runs both `humaneval` and `mbpp`. The report records the four component pass-at-one values and this metric:

```text
evalplus_average = mean(
  humaneval_base_pass_at_1,
  humaneval_plus_pass_at_1,
  mbpp_base_pass_at_1,
  mbpp_plus_pass_at_1
) * 100
```

The metric definition is stored inside the benchmark result. A local report can be compared with an official published EvalPlus average only when the metric definition and unit match. A single HumanEval plus score is not the same metric.

## LiveCodeBench

LiveCodeBench only runs models that are registered in its `lm_styles.py`. The
base model is not registered. This repo ships a small shim that registers the
name `mbft-local` for any local model path and uses the configured model
release date:

```bash
python3 -m mbft.benchmarks.lcb_runner_shim --model mbft-local --local_model_path /model --release_version release_v6 --n 1 --temperature 0.0 --model_release_date 2024-01-01
```

Set `benchmarks.livecodebench.model_release_date` before a real LiveCodeBench
run. The shim only changes the registry entry. It does not change prompts or
scoring.

Build the local LiveCodeBench image with a pinned commit:

```bash
docker build -f docker/lcb.Dockerfile --build-arg LCB_COMMIT=<commit> -t mbft/lcb:latest .
python3 -m mbft.cli benchmarks pin --config configs/eval.yaml --name livecodebench
```

A problem is counted as passed only when every graded case passes.

## What the report records

Each benchmark result records:

- the package version from inside the container
- the dataset or release name
- the container image digest
- the full command
- return code, duration, and log path
- the raw output path and SHA-256
- a fingerprint built from dataset, release, container package version, image
  digest, sandbox, and settings
- the parsed metrics, total, passed, failed, and derived flag

Compare rejects runs with different benchmark fingerprints.

## Compare rules

`compare` refuses to compare runs when any of these differ:

- protocol hash
- fixture manifest hash
- fixture file hashes
- tool schema canonical hash
- benchmark config hash
- enabled benchmark set
- base model lineage
- system prompt hash
- case limit
- sandbox and unsafe permission
- benchmark model hash
- benchmark fingerprint

Smoke runs are always rejected.

## External reference comparison

`compare-reference` reads a published external reference and a local report. It never treats the reference as a local report. It checks model identity, metric definition, unit, and availability before computing a delta.

```bash
python3 -m mbft.cli compare-reference \
  --reference evidence/official_base_eval.json \
  --report build/eval/trained/report.json \
  --out build/eval/compare_reference.json
```

The output says `comparison_kind: external_reference` and `strict: false`. Published sources that do not identify an exact revision produce an `unknown` revision gate. Metrics without a matching local definition are listed under `not_compared`.

See `docs/OFFICIAL_BASELINE.md` for the published base reference.
