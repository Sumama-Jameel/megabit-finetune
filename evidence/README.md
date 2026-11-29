# Evidence

This folder holds the real base model report and the raw benchmark output.

The report is not committed until it is produced on a real GPU. A smoke report
is never accepted as evidence.

Pin the benchmark image digests in `configs/eval.yaml` first. Then run the
script on a free Colab or Kaggle GPU with a pinned model revision:

```bash
REVISION=<model-revision> bash evidence/run_base_eval.sh
```

The script writes:

- `evidence/base_eval/report.json`
- `evidence/base_eval/summary.md`
- `evidence/base_eval/benchmarks/`
- `evidence/base_eval/doctor.json`
- `evidence/base_eval/doctor_sandbox.json`
- `evidence/base_eval/fixtures.json`
- `evidence/base_eval/fixtures_lint.json`

The report records the model lineage, fixture manifest hash, tool schema hash,
system prompt hash, case limit, sandbox, benchmark image digests, benchmark
fingerprints, package versions, git commit, and GPU. Keep the raw files and
logs. They are the proof behind the numbers.
