# CS-GY 6953 Deep Learning, Project 2: Teaching a Small Language Model Arithmetic with LoRA and GRPO

**Team AutoGrad:** Akhil Vardhan Mallipeddu (am16362), Krishna Nikhil Kindi (kk6064)

We adapt the frozen **Qwen2.5-0.5B-Instruct** with a LoRA adapter of **955,392 trainable parameters**
(under the 1M cap) to solve integer arithmetic questions. Training has two stages: a supervised warm
start on the model's own label-verified reasoning traces, then **GRPO**. The full write-up is in
[`report/main.pdf`](report/main.pdf).

## Results

| Model                                      | Validation (300) | Easy           | Medium         | Hard          | Kaggle public     | Kaggle private    |
| ------------------------------------------ | ---------------- | -------------- | -------------- | ------------- | ----------------- | ----------------- |
| Frozen base model (starter prompt)         | 46.67%           | 95%            | 42%            | 3%            | -                 | -                 |
| Supplied GRPO baseline (150 steps)         | 47.00%           | 96%            | 43%            | 2%            | -                 | -                 |
| RFT-RV, SFT only                           | 97.67%           | 100%           | 100%           | 93%           | -                 | -                 |
| **RFT-RV + GRPO (final submission)** | **99.33%** | **100%** | **100%** | **98%** | **0.99444** | **0.99285** |

## Repository layout

Each numbered folder holds the code for one experiment, and its `artifacts/` subfolder holds what
that run produced on Kaggle: logs, validation predictions and metrics, training histories, GRPO
checkpoints or the selected adapter, and the test-set submission. The folders are in the order we
ran them, and the names match the report.

| Folder                                                                          | Method in the report                                                                                                                                                                                              | Validation (SFT only → SFT + GRPO) |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------- |
| [`01_rft`](01_rft)                                                             | **RFT**: rejection-sampling fine-tuning on self-generated traces, then GRPO. Also contains the frozen-base and supplied-baseline evaluations and the controlled variations (no SFT, starter reward, G = 4). | 292 → 298                          |
| [`02_rft_template_weighted_ab`](02_rft_template_weighted_ab)                   | RFT with the `a * b - c` template weighted ×2 in GRPO (A/B test, seeds 42 and 43)                                                                                                                              | 292 → 295 / 296                    |
| [`03_rft_rv`](03_rft_rv)                                                       | **RFT-RV** (rejection-sampling fine-tuning with rationalization and verification), then GRPO. **Final submission.**                                                                                   | 293 → **298**                |
| [`04_rft_rv_process_reward`](04_rft_rv_process_reward)                         | RFT-RV + process reward in GRPO                                                                                                                                                                                   | 292 → 298                          |
| [`05_rft_rv_process_reward_digit_level`](05_rft_rv_process_reward_digit_level) | RFT-RV + process reward + digit-level multiplication                                                                                                                                                              | 288 → 295                          |
| [`06_programmatic_step_by_step`](06_programmatic_step_by_step)                 | Programmatic solutions for the training questions, step-by-step format (used with the instructor's approval)                                                                                                      | 294 → 297                          |
| [`07_programmatic_compact`](07_programmatic_compact)                           | Programmatic solutions, compact format                                                                                                                                                                            | 297 → 295                          |
| [`report`](report)                                                             | LaTeX source, figures and PDF of the report                                                                                                                                                                       |                                     |

Folders 03 to 05 run the same code; they differ only in `variant.json`, which turns on the training
ideas the code calls 1 to 4:

| `variant.json` idea | Name in the report                                                                           |
| --------------------- | -------------------------------------------------------------------------------------------- |
| 1                     | Rationalization (answer-conditioned sampling with the training label as a hint)              |
| 2                     | Product verification against training labels, plus extra samples that split the first factor |
| 3                     | Process reward                                                                               |
| 4                     | Digit-level multiplication                                                                   |

Folder 03 uses ideas 1 and 2, folder 04 uses ideas 1, 2 and 3, and folder 05 uses all four.

Inside each folder:

| Path                              | Contents                                                                                   |
| --------------------------------- | ------------------------------------------------------------------------------------------ |
| `README.md`                     | Detailed description of that experiment's pipeline and settings                            |
| `*.ipynb`                       | The Kaggle notebook used for the run                                                       |
| `data/`, `starter/`           | Competition data and the unmodified starter code                                           |
| `artifacts/`                    | Everything the Kaggle run produced, as downloaded                                          |
| `artifacts/logs/`               | Log of every pipeline step (sampling, SFT, GRPO, checkpoint selection, prediction)         |
| `artifacts/results/`            | Validation predictions (`*_val.jsonl`, `*_val.csv`) and metrics (`*.metrics.json`)   |
| `artifacts/runs/`               | Training statistics and histories, plus GRPO checkpoints or SFT adapters where saved       |
| `artifacts/gen/`                | Per-question pass rates and, where saved, the generated SFT traces                         |
| `artifacts/final_adapter/`      | The selected LoRA adapter                                                                  |
| `artifacts/submission.csv`      | Test-set predictions of that run                                                           |

`02_rft_template_weighted_ab` is the exception: its A/B results are in `artifacts/`, while the RFT
adapter, results and pass rates it started from came with its code and are in `runs/`, `results/` and
`gen/` next to the code.

## Reproducing the final submission

The submission uses the adapter in `03_rft_rv/artifacts/final_adapter` and the exact inference
script `predict.py`. It makes one greedy completion per question, with at most 128 new tokens, a fixed
prompt and the unmodified starter parser.

```bash
cd 03_rft_rv
pip install -r requirements.txt
python predict.py --adapter artifacts/final_adapter --data data/test.csv --output submission.csv
# validation accuracy (overall, by difficulty and by template) and the trainable-parameter count:
python predict.py --adapter artifacts/final_adapter --data data/validation.csv --output val.csv
```

## Retraining

Every folder was run on **Kaggle with GPU T4 ×2 and Internet on**:

1. Upload the folder's code as a Kaggle dataset.
2. Import the folder's notebook (`*.ipynb`) and attach the dataset.
3. Run it with **Save & Run All (Commit)**.

The notebooks call the orchestration script, which runs every step and skips steps that are already done:

| Folders                         | Orchestration script                                                                                        |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `01_rft`, `03` to `05`    | `run_t4x2.py`                                                                                             |
| `02_rft_template_weighted_ab` | `target_ab.py` (reuses the SFT adapter and pass rates of the RFT run, in its `runs/` and `gen/`)      |
| `06`, `07`                  | `run_script.py`                                                                                           |

On any machine with one or two NVIDIA GPUs, `python run_t4x2.py --smoke` (or `run_script.py --smoke`)
runs a short end-to-end test.

**Software:** see `requirements.txt` in each folder (TRL 0.18.1, transformers 4.52.4, PEFT 0.15.2).

**Seeds:** sampling rounds use 0, 1 and 2, and SFT and GRPO use 42. The A/B test uses GRPO seeds 42 and 43.

**Training time:** about 3.1 hours of wall-clock time for the final model on Kaggle's 2 × T4.

## Compliance

- **Frozen base model:** every run prints the LoRA parameter count and asserts that it is at most 1,000,000.
- **Data:** training uses `train.csv` only. The training labels filter the SFT traces and score the GRPO reward. The validation set is used only for evaluation and checkpoint selection, and the test set only for the final prediction.
- **Inference:** no calculator, no external data and no generated labeled problems. Predictions come from one greedy completion of the adapted model, with a fixed prompt that depends on neither the row id nor the difficulty.
