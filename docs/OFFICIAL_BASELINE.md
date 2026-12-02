# Official base model reference

This file records a published base-model evaluation from the model authors. It is a reference, not a local report.

## Source

- Qwen Team, Qwen3 Technical Report, Table 8: https://arxiv.org/html/2505.09388
- Qwen3-0.6B-Base model card: https://huggingface.co/Qwen/Qwen3-0.6B-Base
- Qwen3 release blog: https://qwenlm.github.io/blog/qwen3/
- Retrieved: 2026-12-02

## Published result

The Qwen3 Technical Report evaluates base models with the same pipeline across all compared models. For coding, the report uses EvalPlus as an average of HumanEval, MBPP, HumanEval+, and MBPP+, plus MultiPL-E, MBPP, and CRUX-O.

| Benchmark | Published score |
|---|---:|
| EvalPlus | 36.23 |
| MultiPL-E | 24.58 |
| MBPP | 36.60 |
| CRUX-O | 27.00 |

## What this proves

- The official authors ran a base-model evaluation on Qwen3-0.6B-Base.
- The published coding result is 36.23 on their EvalPlus average.
- The result is real and externally sourced.

## Machine-readable copy

`evidence/official_base_eval.json` is the machine-readable copy of this reference.

## Machine comparison

The machine can read this reference and compare the published EvalPlus score with a local report that computes the same four-part average:

```bash
python3 -m mbft.cli reference validate --reference evidence/official_base_eval.json
python3 -m mbft.cli compare-reference --reference evidence/official_base_eval.json --report build/eval/trained/report.json --out build/eval/compare_reference.json
```

The comparison result says `comparison_kind: external_reference` and `strict: false`. The published table does not identify a revision, so the revision gate is marked `unknown` in the result. The machine only computes a delta when the local report has a matching metric definition and a matching unit.
