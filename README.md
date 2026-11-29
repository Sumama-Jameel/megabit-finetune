# megabit-finetune

A small tool for training a coding agent on real agent sessions.

You can use it in two ways:

- CPT: the model learns from whole sessions, step by step.
- SFT: the model learns only the assistant replies and final answers.

It also has one evaluation tool. It checks tool calls, tool choice, tool
arguments, recovery after failed commands, direct answers without tools,
coding, and following instructions.

The repo does not include the data or a model. You bring the data.

## What you need

- Python 3.10 or newer
- A corpus folder with episode rows
- Packages: torch, transformers, jinja2, peft, pyyaml
- A GPU for real training

You can test the setup without a GPU by using the dry run command below.

## Five steps

Install:

```bash
pip install -e ".[train,eval,dev]"
```

Split the episodes:

```bash
python3 -m mbft.cli splits --corpus /path/to/corpus --out build
```

Test the one episode that needs internet only for tests:

```bash
python3 tools/run_network_tests.py --corpus /path/to/corpus --out build/network
```

Build training data:

```bash
python3 -m mbft.cli cpt --corpus /path/to/corpus --split build/splits.json --out build/cpt
python3 -m mbft.cli sft --corpus /path/to/corpus --split build/splits.json --out build/sft
```

Check the base model first:

```bash
python3 -m mbft.cli eval --model Qwen/Qwen3-0.6B-Base --arm base --fixtures fixtures --out build/eval/base --dry-run --eval-config configs/eval.yaml
```

Train:

```bash
python3 -m mbft.cli train-cpt --config configs/cpt.yaml
python3 -m mbft.cli train-sft --config configs/sft.yaml
```

Check the trained model:

```bash
python3 -m mbft.cli eval --model /path/to/trained/model --arm trained --fixtures fixtures --out build/eval/trained --eval-config configs/eval.yaml
python3 -m mbft.cli compare --base build/eval/base/report.json --trained build/eval/trained/report.json
```

## What you get

- `build/cpt`: data for whole-session training
- `build/sft`: data for answer-only training
- `build/eval`: reports with pass counts for each test leg
- `runs`: checkpoints from training

The eval uses the same prompts and settings for both models. That makes the
numbers comparable.

## Send me your score

If you use this, please email me your eval score:

sumamajamil2005@gmail.com

You can also post on LinkedIn and tag me:

https://www.linkedin.com/in/sumama-jameel/

I would be glad to see what you built.

## License

MIT
