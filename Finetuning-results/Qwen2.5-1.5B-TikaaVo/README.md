# Fine-tuning results: TikaaVo

Tool-calling fine-tune study of `Qwen/Qwen2.5-1.5B-Instruct` on
[megabit-trajectories](https://huggingface.co/datasets/Sumama-Jameel/megabit-trajectories).

This is an independent study by Tikhon Vodyanov. The numbers below are the
headline results; the full methodology, ablations, per-category BFCL table, and
limitations are in the
[full report](https://github.com/TikaaVo/megabit-tool-adapter/blob/main/REPORT.md).

## Protocol

| | |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct |
| Adaptation | LoRA r=16, 2 epochs, 23 optimizer steps, lr 5e-5, max_len 12,288, accum 8 |
| Loss | assistant tokens only; narration on call turns masked; tool-call tokens weighted by call frequency; tool-name tokens x4; repo-balanced sampling |
| Train / val / test | 24 / 5 / 14 episodes, `packaging` held out entirely |
| Tool eval | 30 probes over five target tools, teacher-forced next action, plus a forced-choice metric |
| Code eval | EvalPlus HumanEval(+), MBPP(+); GSM8K and IFEval as retention checks |
| External | BFCL V4 single-turn, prompting mode, official CLI + checker |

`exp3` is the main fine-tuned run described here. Two earlier runs (`exp1`, lr
1e-4; `exp2`, lr 5e-5 with tool weighting) are in the full report as ablations.

## Base vs fine-tuned

### Tool calling on the held-out repo

| metric | base | fine-tuned (exp3) | delta |
|---|---|---|---|
| emits a parseable call | 10/30 (33.3%) | 28/30 (93.3%) | +60.0 |
| correct tool name | 3/30 (10.0%) | 11/30 (36.7%) | +26.7 (p=0.039) |
| forced-choice top-1 | 12/30 (40.0%) | 12/30 (40.0%) | 0 |

The gain is almost entirely emission -- the model stops narrating and starts
calling -- not selection. Forced-choice accuracy is unchanged at 40%.

### Code retention

| metric | base | fine-tuned (exp3) | delta |
|---|---|---|---|
| HumanEval | 52.4 | 50.6 | -1.8 |
| HumanEval+ | 47.0 | 45.7 | -1.3 (p=0.82) |
| MBPP | 56.1 | 54.5 | -1.6 |
| MBPP+ | 48.7 | 47.6 | -1.1 (p=0.61) |
| GSM8K | 56.5 | 56.8 | +0.3 |
| IFEval | 44.5 | 44.2 | -0.3 |

Code and general performance stay within noise. The more aggressive `exp1`
(lr 1e-4) lost 7.4 HumanEval+ points (p=0.023), which is why lr 5e-5 and the
loss-masking details matter.

### External tool benchmark: BFCL V4 single-turn

Full 3,641 cases, prompting mode, official checker.

| metric | base | fine-tuned (exp3) | delta |
|---|---|---|---|
| overall | 64.2% | 63.2% | -1.0 (p=0.0017) |
| non-live | 74.1% | 73.2% | -0.9 |
| live | 58.1% | 57.0% | -1.1 |
| macro over 13 categories | 63.5% | 61.8% | -1.7 |

Paired over cases: 51 fixed, 89 broken. This is a real, small regression, not
noise. The loss concentrates in `irrelevance` (-2.1), `live_irrelevance` (-2.6),
`simple_javascript` (-6.0) and `simple_java` (-4.0).

## Verdict

Fine-tuning improved MegaBit tool-call performance very significantly, but the
gain does not fully generalize. It is largely useful for the specific case the
dataset was built for: an agent using this exact eight-tool vocabulary whose
failure mode is narrating instead of acting. The corpus is a tool-calling
dataset, not a coding dataset, and contains almost no tool-selection signal, so
selection did not improve and code ability is only preserved by the gentler
recipe rather than enhanced.

Machine-readable headline numbers are in `results.json`.

Full report: https://github.com/TikaaVo/megabit-tool-adapter/blob/main/REPORT.md
Study repository: https://github.com/TikaaVo/megabit-tool-adapter

## Contributor

- Tikhon Vodyanov, https://github.com/TikaaVo, https://www.linkedin.com/in/tikhon-vodyanov-04007b331/
