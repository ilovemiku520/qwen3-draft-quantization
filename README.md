# 课程作业 | Qwen3 草稿模型量化与推测性解码

**Big Data Analysis coursework** · Does quantizing the draft model change the time it takes Qwen3 to generate an answer?

This repository contains the benchmark and analysis code. The two runners use the same target model and compare three decoding configurations on synthetic prompts for structured text, programming, and prose.

| Arm | Target | Draft |
| --- | --- | --- |
| A | Qwen3-4B | None |
| B | Qwen3-4B | Qwen3-0.6B in BF16 |
| C | Qwen3-4B | Qwen3-0.6B with NF4 weights and BF16 computation |

The repository includes the prompt definitions and tensor shape metadata. It excludes model weights, recorded responses, timing logs, and slides. Run the benchmark locally to generate the analysis inputs.

## Check the design without a GPU

From the repository root, use Python 3.11 or later. This test uses the standard library and reads no model files.

```sh
python -m unittest discover -s tests -v
```

The test checks that the expanded trial preserves the original prompts, that every prompt receives all three configurations, and that the second round reverses the order. It also checks the Python schedule against the data in `run/Schedule.lean`.

## Collect new measurements

Use a separate Python 3.11 environment and a CUDA GPU with BF16 support and enough memory for the target and both drafts. The reference setup used an NVIDIA L4, PyTorch 2.8.0, Transformers 4.57.3, Accelerate 1.12.0, bitsandbytes 0.48.2, Safetensors 0.6.2, and NumPy 2.2.6.

Provide the two local model folders with their tokenizer files, configuration, and weights. The expected revision IDs are in `MODELS` in each runner. Verify them before running, since the scripts check the files but do not authenticate the checkpoints.

The following shell commands assume a fresh checkout. Replace both absolute model paths. Each runner writes `result.json` in its working directory.

```sh
set -e
TARGET=/models/Qwen3-4B
DRAFT=/models/Qwen3-0.6B
mkdir -p data
mkdir data/baseline-run data/expanded-run
(
  cd data/baseline-run
  python ../../run/qwen_trial.py --target "$TARGET" --draft "$DRAFT"
)
(
  cd data/expanded-run
  python ../../run/phase_trial.py --target "$TARGET" --draft "$DRAFT" --rounds 2
)
cp data/baseline-run/result.json data/baseline.json
cp data/expanded-run/result.json data/expanded.json
```

The first run uses 12 prompts. The expanded run repeats them and adds 12 more. It records CUDA events around forward calls. Analyze the runs separately because their prompts overlap and their timing instrumentation differs.

## Analyze the recordings

Switch to a separate analysis environment. The reference analysis used Python 3.13.2. Run from the repository root with assertions enabled.

```sh
python -m pip install -r requirements.txt
python analyse.py --regression
python mix.py data/expanded.json
```

For just the timing summaries, use `python analyse.py` with the standard library. The main script reads both JSON inputs from `data/`. The mix script uses only the expanded input.

| Output | What to inspect |
| --- | --- |
| `recalculated/setup.csv`, `requests.csv`, `stages.csv` | Setup, request wall times, and individual forward calls |
| `recalculated/attribution.csv` | Paired changes in forward-call frequency and duration |
| `recalculated/intervals.csv` | Prompt-level regression estimates and pointwise intervals |
| `recalculated/expanded/welch.json` | Welch test and Holm-adjusted pairwise comparisons |
| `recalculated/prediction/predictions.csv` | Predictions for held-out prompts and leave-one-out checks |
| `diagnostics.csv` | Estimated latency as the share of structured prompts changes |

The regression uses the paired latency difference between C and B, averaged over rounds within each prompt. It compares task categories with structured text as the reference and checks HC2 standard errors. The prompts were written for this benchmark. Interval estimates depend on the model assumptions, and the timing decomposition alone cannot establish causality.

## Optional Lean checks

Use Lean 4.19.0. The schedule and tensor checks require no GPU. The tensor metadata contains shapes, data types, and byte offsets only.

```sh
lean -s 65536 run/Schedule.lean
(
  cd weights
  python weights_proof.py
  lean -s 65536 Weights.lean
)
```

After running the regression, inspect the generated checks with commands such as `lean -s 65536 recalculated/expanded/Paired.lean`. The checks cover the encoded finite calculations. Timing accuracy, sampling assumptions, and numerical distribution functions remain outside their scope.

## References

- [Leviathan, Kalman and Matias, Fast Inference from Transformers via Speculative Decoding, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)
- [PyTorch CUDA timing and asynchronous execution](https://docs.pytorch.org/docs/2.8/notes/cuda.html#asynchronous-execution)
- [Kitagawa, Components of a Difference Between Two Rates, 1955](https://doi.org/10.1080/01621459.1955.10501299)

## License

Original contributions are licensed under [MIT + NO CLAUDE (MITNC-1.0)](LICENSE). Qwen models, third-party metadata and dependencies retain their own terms.
