# Runbook

This runbook covers a free GPU run on Google Colab or Kaggle, and a CPU only
smoke run. It does not need a paid service.

## 1. Check the machine

CPU or GPU:

```bash
python3 -m mbft.cli doctor --target auto --fixtures fixtures
```

Sandbox and benchmark machine:

```bash
python3 -m mbft.cli doctor --target sandbox --fixtures fixtures --config configs/eval.yaml
python3 -m mbft.cli doctor --target bench --fixtures fixtures --config configs/eval.yaml
```

If the doctor reports a failure, fix that first. Do not start a training run
on a machine that failed the doctor.

## 2. Verify fixtures

```bash
python3 -m mbft.cli fixtures verify --fixtures fixtures
python3 -m mbft.cli fixtures lint --fixtures fixtures
```

Verification checks hashes. Lint checks that every expected call matches the
tool schema.

## 3. Unpack the corpus

A versioned corpus bundle is generated read-only, kept out of git, verified by a
committed digest. All **72** published episodes; `catalog.json` + `splits/`.

```bash
python3 tools/package_corpus.py --source /path/to/corpus --out dist/corpus-v4.zip
python3 tools/release.py verify-release dist/corpus-v4.zip --manifest CORPUS_ZIP_SHA256.txt
unzip dist/corpus-v4.zip -d corpus-bundle
python3 corpus-bundle/corpus/verify.py
python3 -m mbft.cli splits --corpus corpus-bundle/corpus --out build
```

The episode folders use the real 16-character IDs. Do not rename them. Use
`corpus` as the `--corpus` argument for all data commands. Every episode includes
its `evidence` folder, including `briefing_policy.json`. See `sft_exclusions.json`
for **21 briefing-ineligible** episodes and **0 schema-invalid** action-only
episodes; tier membership comes from the corpus. Both builders respect corpus tier.

## 4. Pin benchmark images

```bash
python3 -m mbft.cli benchmarks pin --config configs/eval.yaml
```

Put the printed digests into `configs/eval.yaml`. Set
`benchmarks.livecodebench.model_release_date` for a real LiveCodeBench run.

## 5. Build data

```bash
python3 -m mbft.cli splits --corpus /path/to/corpus --out build
python3 -m mbft.cli cpt --corpus /path/to/corpus --split build/splits.json --out build/cpt
python3 -m mbft.cli sft --corpus /path/to/corpus --split build/splits.json --out build/sft
```

## 6. Real base run

```bash
python3 -m mbft.cli eval --model Qwen/Qwen3-0.6B-Base --arm base --fixtures fixtures --out build/eval/base --eval-config configs/eval.yaml
```

This is the run that produces a real report. It uses the real model, the real
fixtures, and the real coding benchmarks.

For a base run without coding benchmarks:

```bash
python3 -m mbft.cli eval --model Qwen/Qwen3-0.6B-Base --arm base --fixtures fixtures --out build/eval/base --eval-config configs/eval.yaml --skip-benchmarks
```

## 7. Train

```bash
python3 -m mbft.cli train-cpt --config configs/cpt.yaml
python3 -m mbft.cli train-sft --config configs/sft.yaml
```

Training writes `checkpoint_manifest.json` outside the checkpoint directory.
That file is the external hash record. It is not trusted from inside the
checkpoint.

Training exits zero with a pending verification state. Final selection happens
after evaluation.

## 8. Real trained run

For an adapter:

```bash
python3 -m mbft.cli eval --model Qwen/Qwen3-0.6B-Base --adapter runs/sft/adapter --arm trained --fixtures fixtures --out build/eval/trained --eval-config configs/eval.yaml
```

For a full merged model:

```bash
python3 -m mbft.cli eval --model runs/cpt/final --base-model Qwen/Qwen3-0.6B-Base --arm trained --fixtures fixtures --out build/eval/trained --eval-config configs/eval.yaml
```

## 9. Compare

```bash
python3 -m mbft.cli compare --base build/eval/base/report.json --trained build/eval/trained/report.json --out build/eval/compare.json
```

The compare command exits non zero when the reports are not comparable.

## 10. Verify a checkpoint

```bash
python3 -m mbft.cli verify-run --checkpoint runs/sft/adapter --config configs/sft.yaml --eval-report build/eval/trained/report.json --checkpoint-manifest runs/sft/checkpoint_manifest.json
```

This checks the external checkpoint manifest, the merge when configured, and
the post training gates. A failed merge is a hard failure, not a warning.

For a full CPT checkpoint use `--checkpoint runs/cpt/final` with
`--checkpoint-manifest runs/cpt/checkpoint_manifest.json`.

## Smoke run

The smoke run is only for wiring:

```bash
python3 -m mbft.cli eval --model smoke --arm smoke --fixtures fixtures --out build/eval/smoke --smoke --eval-config configs/eval.yaml
```

The report is marked `mode: smoke` and `compare` rejects it.

## Free GPU notes

- Colab free tier can disconnect. Save the run output to Google Drive.
- Kaggle sessions have a time limit. Split training and evaluation into two
  sessions if needed.
- Pin the model revision in `configs/cpt.yaml` and `configs/sft.yaml` before a
  real run.
- Keep the raw benchmark output files and their log files. They are the
  evidence behind the numbers.

## Leakage audit and NOT_RUN honesty

The `splits`, `cpt`, and `sft` commands run a read-only leakage audit after the
split is loaded and before any data is written. `leakage.audit` checks for an
episode in both train and eval or val, a `research_only` episode in train, a
hidden test patch copied into a training message, and an evaluation fixture
prompt copied into a training message. Problems are a hard failure: the command
exits non-zero (2). The audit is written as `leakage.json` next to
`splits.json`. The standalone `mbft leakage` command runs the same check.

Every evaluation leg records `status`. `ran` means it ran; `not_run` means it
did not run and carries a `reason`. A `not_run` leg is never a silent skip and
never a fake score, and a `total: 0` leg cannot be `ran`. Training records a
`decisions` block in `run_config.json`. These are facts only: dtype requested
and resolved with any downgrade reason, attention requested and resolved with
any downgrade reason, gradient checkpointing, optimizer and implied optimizer
state dtype as configured, batch and accumulation, and a `sequence_length`
median measured from the data. Training-time behavior is not claimed; in this
environment `torch` and a GPU are absent and training was not run.
