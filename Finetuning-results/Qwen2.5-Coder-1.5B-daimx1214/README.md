# Qwen2.5-Coder-1.5B — Daim Ali (daimx1214)

Negative result: 1 epoch of SFT on rebalanced MegaBit does **not** beat the base
model. By [Daim Ali](https://github.com/Daimx1214) (CS student, Muhammad Nawaz
Sharif University of Agriculture, Multan, Pakistan —
[LinkedIn](https://www.linkedin.com/in/daimx1214/)).

## Results (Session C2, verified comparable, same protocol both arms)

| Leg | Base | Fine-tuned | Delta |
|---|---|---|---|
| Tool call | 8 / 172 (4.7%) | 8 / 172 (4.7%) | 0 |
| Recovery from failure | 0 / 75 (0%) | 0 / 75 (0%) | 0 |
| No-tool (answer directly) | 14 / 40 (35%) | 10 / 40 (25%) | **−4** |
| Instruct (general) | 25 / 30 (83.3%) | 25 / 30 (83.3%) | 0 |
| Coding (HumanEval / MBPP / LiveCodeBench) | not measured | not measured | — |
| **Total (4 measured legs)** | **47 / 317 (14.8%)** | **43 / 317 (13.6%)** | **−4** |

Runs: base `20261202T193202Z-base`, trained `20261202T195429Z-trained`.
`compare.json`: `comparable: true`, all gates ok, protocol hash identical for
both arms. `verification.json`: verify-run ok (checkpoint 4 checked, 0
mismatches; forgetting max_drop 0).

## What this means

- The dataset as built does not make this model better. Tool calls and
  recovery are flat at near-zero for both arms; the only move is no-tool
  getting *worse* — the model now reaches for tools where none are needed
  (same tool-overuse direction as Abdul's earlier result).
- No forgetting: instruct held at 25/30.
- Recovery 0/75 for **both** arms is suspicious, not just a training failure —
  the leg may be measuring fixture difficulty, not the model.
- Planning was never measured: no plan annotation exists in the data
  (`has_plan_annotation: False` on all SFT rows).

## Method

- **Model:** Qwen/Qwen2.5-Coder-1.5B-Instruct (both arms; trained = base + LoRA adapter).
- **Data:** MegaBit trajectories, 72 episodes verified. SFT build 1,048 rows
  after rebalancing: tool_use downsampled 781 → 380 rows, +350 Dolly
  direct-answer rows, +100 synthetic refusal rows (labelled). Token audit after
  rebalance: tool 48.81%, direct_answer 29.8%, final_answer 10.64%, no_tool
  9.46%, refusal 1.29% (`mix_table.json`).
- **Training:** SFT, 1 epoch, LR 2e-5, LoRA r16/a32, max_len 6144, gradient
  checkpointing on. Session B5, 66/66 steps, train_loss 1.724
  (`Megabit_FineTune_Kaggle_SessionB5.ipynb`). Adapter sha256
  `05c1a728e83bd70448fe72292aa80536794c162a35a8f15d8bc7399faef59165`, public
  Kaggle Dataset: https://www.kaggle.com/datasets/daimx1214/megabit-sft-adapter
  (files nested `adapter/adapter/` — the eval notebook loads from there).
- **Eval:** `Megabit_FineTune_Kaggle_SessionC2.ipynb`, repo commit
  `ebba1de3fb0514ad98152208f9d2f750f4909167`, trajectories commit
  `81cd49261263e44157561491d4eebee2da3af958`. Base eval re-run fresh in the same
  session so `compare` sees an identical protocol.
- **Avoided V1/V2 mistakes:** no 4096 truncation of 15k-token episodes,
  validation not 3 episodes, token-balance (not row-balance) gating, merge
  verified by adapter tree hash (not base weights returned).

## Coding benchmarks — why unmeasured

HumanEval / MBPP / LiveCodeBench were attempted 9 times on Kaggle T4 and never
produced a score for either arm. EvalPlus timed out in every full run (only
~25–31 of 164 HumanEval samples in 60–120 minutes) across three execution
paths (the `evalplus.evaluate` CLI, a direct `run_codegen` helper, a standalone
subprocess). A 3-problem smoke test was fast (~8s/problem) in every path, but
sustained generation on the full run ran ~20x slower (~144–232s/problem). The
root cause was never identified, and the remaining Kaggle quota could not
support another full attempt. This gap is stated here rather than filled with
a number from an incomplete run. The adapter above is public if a maintainer
wants to run the benchmarks elsewhere.

## Files

- `Megabit_FineTune_Kaggle_SessionB5.ipynb` — training (retrain; the first
  adapter was lost to a Kaggle Quick Save that persists notebook text only)
- `Megabit_FineTune_Kaggle_SessionC2.ipynb` — base + trained eval, compare,
  verify-run
- `base_report.json`, `trained_report.json`, `compare.json`,
  `verification.json`, `base_summary.md`, `trained_summary.md`, `verify_run.log`
- `mix_table.json` — token balance of the rebalanced SFT mix
- `eval_results.json` — compact summary of the comparison above
