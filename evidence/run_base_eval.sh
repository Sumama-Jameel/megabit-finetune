#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/evidence/base_eval"
MODEL="${MODEL:-Qwen/Qwen3-0.6B-Base}"
REVISION="${REVISION:-}"

if [[ -z "$REVISION" ]]; then
  echo "REVISION is required for a real evidence run" >&2
  exit 1
fi

mkdir -p "$OUT"

python3 -m mbft.cli doctor --target sandbox --fixtures "$ROOT/fixtures" --config "$ROOT/configs/eval.yaml" --json > "$OUT/doctor_sandbox.json"
python3 -m mbft.cli doctor --target bench --fixtures "$ROOT/fixtures" --config "$ROOT/configs/eval.yaml" --json > "$OUT/doctor.json"
python3 -m mbft.cli fixtures verify --fixtures "$ROOT/fixtures" > "$OUT/fixtures.json"
python3 -m mbft.cli fixtures lint --fixtures "$ROOT/fixtures" > "$OUT/fixtures_lint.json"

args=(
  eval
  --model "$MODEL"
  --revision "$REVISION"
  --arm base
  --fixtures "$ROOT/fixtures"
  --out "$OUT"
  --eval-config "$ROOT/configs/eval.yaml"
)

python3 -m mbft.cli "${args[@]}" | tee "$OUT/run.json"
