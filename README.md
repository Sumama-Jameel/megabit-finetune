# megabit-finetune

A small, honest tool for training and checking a coding agent on real agent
sessions.

It supports two training paths:

- CPT: the model learns from whole sessions, step by step. Loss is masked to
  assistant turns, and long sessions keep the system block plus the most
  recent whole turns (a turn is never split).
- SFT: the model learns only from assistant replies and final answers.

It also has one evaluation tool. It checks tool calls, tool choice, tool
arguments, recovery after failed commands, direct answers without tools,
coding, and instruction following.

The repo does not include data or model weights. You bring the data. The
default model is `Qwen/Qwen3-0.6B-Base`, which is small enough to run on a free
GPU.

## What you need

- Python 3.10 or newer
- A corpus folder with episode rows
- A GPU for real training and real benchmark runs
- Docker for the real benchmark sandbox
- A free Google Colab or Kaggle account if you do not own a GPU

On a CPU only machine you can still build data and run the smoke check. The
smoke check proves the wiring works. It is not a score and it must never be
reported as one.

There is no isolated VM mode. Real benchmarks run in a hardened Docker
container by default. Unsafe local execution is explicit, opt in, and recorded.

## Install

Full training and evaluation:

```bash
pip install -e ".[train,eval,dev]"
```

Data build and smoke check only:

```bash
pip install -e ".[dev]"
```

Benchmark packages are separate because they are heavy and are only needed on
a benchmark machine:

```bash
pip install -e ".[bench]"
```

## Free GPU path

Use Google Colab or Kaggle with a free GPU. Run the install command, clone this
repo, and then follow the same steps below. Nothing here needs a paid service.
If Docker is not available inside the notebook, run the model checks with
`--skip-benchmarks` and move the benchmark run to a Docker machine. Do not
claim a coding score without a real benchmark run.

## Five steps

Split the episodes:

```bash
python3 -m mbft.cli splits --corpus /path/to/corpus --out build
```

Build training data:

```bash
python3 -m mbft.cli cpt --corpus /path/to/corpus --split build/splits.json --out build/cpt
python3 -m mbft.cli sft --corpus /path/to/corpus --split build/splits.json --out build/sft
```

Check the machine and the fixtures:

```bash
python3 -m mbft.cli doctor --target sandbox --fixtures fixtures
python3 -m mbft.cli doctor --target bench --fixtures fixtures --config configs/eval.yaml
python3 -m mbft.cli fixtures verify --fixtures fixtures
python3 -m mbft.cli fixtures lint --fixtures fixtures
```

Pin the benchmark images once, then put the printed digests into
`configs/eval.yaml`:

```bash
python3 -m mbft.cli benchmarks pin --config configs/eval.yaml
```

Check the base model first. This is a real run. It uses the real model, the
real fixtures, and the real coding benchmarks:

```bash
python3 -m mbft.cli eval --model Qwen/Qwen3-0.6B-Base --arm base --fixtures fixtures --out build/eval/base --eval-config configs/eval.yaml
```

If you only want to check wiring on a CPU, use the smoke check. It is clearly
marked as smoke and its report cannot be compared:

```bash
python3 -m mbft.cli eval --model smoke --arm smoke --fixtures fixtures --out build/eval/smoke --smoke --eval-config configs/eval.yaml
```

Train:

```bash
python3 -m mbft.cli train-cpt --config configs/cpt.yaml
python3 -m mbft.cli train-sft --config configs/sft.yaml
```

Training writes checkpoints and external manifests. It exits zero with a
pending verification state when no eval report has been supplied. Selection is
never based on training loss.

Check the trained adapter:

```bash
python3 -m mbft.cli eval --model Qwen/Qwen3-0.6B-Base --adapter runs/sft/adapter --arm trained --fixtures fixtures --out build/eval/trained --eval-config configs/eval.yaml
```

For a full merged model, pass the original base identity:

```bash
python3 -m mbft.cli eval --model runs/cpt/final --base-model Qwen/Qwen3-0.6B-Base --arm trained --fixtures fixtures --out build/eval/trained --eval-config configs/eval.yaml
```

Compare. The compare command refuses smoke runs and any difference in protocol,
fixtures, tools, system prompt, case count, sandbox, benchmark image, base
lineage, or benchmark settings:

```bash
python3 -m mbft.cli compare --base build/eval/base/report.json --trained build/eval/trained/report.json --out build/eval/compare.json
```

Verify the checkpoint and finish selection:

```bash
python3 -m mbft.cli verify-run --checkpoint runs/sft/adapter --config configs/sft.yaml --eval-report build/eval/trained/report.json --checkpoint-manifest runs/sft/checkpoint_manifest.json
```

## Evidence

`evidence/run_base_eval.sh` runs the real base model check on a free GPU and
writes the report, the raw benchmark files, and the machine check to
`evidence/base_eval/`. A smoke report is never accepted as evidence.

An official published coding baseline is also recorded in
`docs/OFFICIAL_BASELINE.md` and `evidence/official_base_eval.json`. The machine
can validate it and compare a matching local report:

```bash
python3 -m mbft.cli reference validate --reference evidence/official_base_eval.json
python3 -m mbft.cli compare-reference --reference evidence/official_base_eval.json --report build/eval/trained/report.json --out build/eval/compare_reference.json
```

The result is labeled as an external reference, not a local report.

## Fine-tuning results

Results from fine-tuning on the corpus are collected in `Finetuning-results`:

- `Qwen2.5-Coder-1.5B-abdul15x`: schema validity and tool-name accuracy before
  and after fine-tuning.
- `Qwen2.5-1.5B-TikaaVo`: base vs fine-tuned tool calling, code retention, and
  BFCL results from an independent study by Tikhon Vodyanov.
  Full report: https://github.com/TikaaVo/megabit-tool-adapter/blob/main/REPORT.md

These are external studies. Their numbers are not local `eval` reports and are
not comparable to the checks produced by this tool.

## Corpus ZIP

A versioned corpus bundle is generated, kept out of git, and verified by a committed
digest (`CORPUS_ZIP_SHA256.txt`). Build it read-only from the release, then unzip:

The published corpus has 72 trajectories, 2,787 raw tool calls on the
transcript, and 2,482 shipped tool calls.

```bash
# generate (reads catalog.json; no training_manifest.json; source not modified)
python3 tools/package_corpus.py --source /path/to/corpus --out dist/corpus-v4.zip
# verify downloaded bundle against committed digest
python3 tools/release.py verify-release dist/corpus-v4.zip --manifest CORPUS_ZIP_SHA256.txt
unzip dist/corpus-v4.zip -d corpus-bundle
python3 corpus-bundle/corpus/verify.py
python3 -m mbft.cli splits --corpus corpus-bundle/corpus --out build
```

The folder names are the real episode IDs, not `episode_001`. The data is
unchanged. Every episode includes its `evidence` folder. `CORPUS_ZIP_SHA256.txt`
records contract version, release digest, row counts and file count. `sft_exclusions.json`
is a generated audit view: **21 briefing-ineligible** episodes and **0 schema-invalid**
action-only episodes, traced to corpus rule ids; counts are generated, not prose.

## What is real

Every real report records:

- the model id, lineage, and pinned revision when supplied
- the adapter path and its tree hash when an adapter is used
- the fixture hashes and the tool schema hash
- the protocol hash and parser mode
- the system prompt hash and case limit
- the sandbox backend and unsafe permission
- the benchmark model hash
- the package versions, git commit, platform, and GPU
- the full benchmark command, return code, duration, log path, raw output path, and output hash
- the container image digest and package version from inside the container
- the official coding benchmark `pass@1` for base and plus
- the second coding benchmark `pass@1` when it runs

A missing benchmark is recorded as unavailable or derived. It is never filled
with a fake pass count.

## Coding benchmarks

See `docs/BENCHMARKS.md` for the exact commands, the install steps, the model
registry shim, and the Docker images. The `eval` command runs both benchmarks
for you and stores the raw files and hashes.

## What you get

- `build/cpt`: data for whole-session training
- `build/sft`: data for answer-only training
- `build/eval`: reports with pass counts and hashes for each test leg
- `runs`: checkpoints and checkpoint manifests from training

The eval uses the same prompts, fixtures, tool schema, and parser for both
models. That is what makes the numbers comparable.

## Send me your score

If you use this, please email me your eval score:

sumamajamil2005@gmail.com

You can also post on LinkedIn and tag me:

https://www.linkedin.com/in/sumama-jameel/

I would be glad to see what you built.

## Contributors

- Sumama Jameel, https://github.com/Sumama-Jameel
- Abdul Moueed, https://github.com/abdul15x, https://www.linkedin.com/in/abdul15/
- Tikhon Vodyanov, https://github.com/TikaaVo, https://www.linkedin.com/in/tikhon-vodyanov-04007b331/
- Daim Ali, https://github.com/Daimx1214, https://www.linkedin.com/in/daimx1214/

## License

MIT
