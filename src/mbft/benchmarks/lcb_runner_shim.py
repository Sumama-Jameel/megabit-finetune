"""Run LiveCodeBench with a local model not present in its registry."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime


def main() -> None:
    from lcb_runner.lm_styles import LanguageModel, LanguageModelStore, LMStyle
    from lcb_runner.runner.main import main as runner_main

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model_release_date", required=True)
    known, rest = parser.parse_known_args(sys.argv[1:])
    try:
        release_date = datetime.fromisoformat(known.model_release_date)
    except ValueError as exc:
        raise SystemExit(f"invalid model release date: {known.model_release_date}") from exc
    LanguageModelStore["mbft-local"] = LanguageModel(
        model_name="mbft-local",
        model_repr="mbft-local",
        model_style=LMStyle.GenericBase,
        release_date=release_date,
        link=None,
    )
    sys.argv = [sys.argv[0], *rest]
    runner_main()


if __name__ == "__main__":
    main()
