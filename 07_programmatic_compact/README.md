# Compact script-trace variant

Run `Project2_Compact.ipynb` on Kaggle (GPU T4 x2) or Colab, or `python run_script.py`.
Same pipeline as the long-format script run below, with three changes (variant.json):

- **Compact format** (`script_traces.solve_compact`): `66-41=25`, `17*9=153`,
  `5*9=45 / 54+45=99`, `95-19=76 / 76*8=608`, `57*7=399 / 57*9=513 / 3990+513=4503 / 4503-22=4481`.
  Longest solution 53 tokens (was 110).
- **2 SFT epochs** (was 4).
- **Split training questions**: SFT on 1200 (2/3 per template), GRPO and its pass-rate
  stats on the other 600, so GRPO is not run on questions SFT memorised (in the long run the
  GRPO training reward reached 1.0 by step ~100).

Unchanged: LoRA attn4_mlp1, GRPO 500 steps x 64 completions, lr 3e-5, step reward
0.02 + 0.70 correct + 0.28 x step fraction, checkpoint selection on validation, inference.

---

# Script-trace variant

Run `Project2_Compact.ipynb` (previously `Project2_Script.ipynb`) on Kaggle (GPU T4 x2) or Colab, or `python run_script.py` on any machine with 1-2 GPUs.

- `script_traces.py` writes a worked solution for each of the 1800 TRAINING questions (only
  `data/train.csv` is accepted) and keeps it only if its final value equals the label
  (1800/1800 do). It splits every add/subtract into tens then ones and every multiplication into
  tens and ones; the longest solution is 110 tokens (the inference limit is 128).
- `sft.py` trains a fresh LoRA (attn4_mlp1, 955,392 params) on them (4 epochs, lr 2e-4).
- `grpo.py --reward script` (`rewards.script_reward`): 0.02 valid FINAL + 0.70 correct +
  0.28 x fraction of the script's step lines present in the completion. The instructor approved
  using script-written training solutions for SFT and in the GRPO reward.
- Checkpoint selection on validation; `submission.csv` (best GRPO checkpoint) and
  `submission_sft.csv` (SFT only); `results/variant_summary.md` says which is better on validation.
- Inference is unchanged: fixed prompt, one greedy completion <= 128 tokens, starter parser,
  no Python arithmetic.

---

# Deep Learning Project 2: variant runs (ideas 1-4 on top of v1)

This code is the v1 pipeline (the submitted model: 298/300 on validation) with four optional ideas.
`variant.json` says which ones are on; the three zips differ **only** in that file.

| Zip                     | variant.json ideas |
| ----------------------- | ------------------ |
| `dlp2_ideas_12.zip`   | 1, 2               |
| `dlp2_ideas_123.zip`  | 1, 2, 3            |
| `dlp2_ideas_1234.zip` | 1, 2, 3, 4         |

| Idea                                                           | Where                                                                        | What changes                                                                                                                                                                                                                                                                                                                                                                                                   |
| -------------------------------------------------------------- | ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Answer-conditioned self-distillation (STaR rationalization) | `traces.hint_plan`, `rft.py` phase 2                                     | Questions with fewer than 2 accepted traces are sampled again (16 samples) with the **training** label as a hint. Hinted traces are kept only if they contain no hint words, show real intermediate lines, contradict no training label, and (for A * B - C) reproduce at least one label-bank partial product when the bank knows one. The hint is dropped: SFT pairs the trace with the normal prompt. |
| 2. Bidirectional decomposition + label-bank verification       | `traces.label_bank`, `product_check`, `slot_credit`, `sampling_plan` | The **label bank** is the 300 `N * N` training rows (two-digit x one-digit, both orders). A * B - C questions get 4 extra samples that split the first factor. Traces that state a product contradicting a label are dropped; label-verified traces are preferred.                                                                                                                                     |
| 3. Process-based GRPO reward                                   | `rewards.process_reward`                                                   | 0.80 correct answer + 0.08 tens partial + 0.08 ones partial (label-bank values, either factor split) + 0.04 valid FINAL line. Unavailable partials move their weight to the answer term.                                                                                                                                                                                                                       |
| 4. Digit-level multiplication                                  | `common.TASK_DIGITS`, `FEWSHOT_DIGITS`, `traces.digit_level`           | New fixed inference prompt and round-0 demos: products are built from single-digit partial products (40 * 30, 7 * 30, 40 * 6, 7 * 6) and added. Preferred in selection, not forced (see below).                                                                                                                                                                                                                |

**Compliance.** Python computes no arithmetic value anywhere: the hint and the bank are training labels, checks are string comparisons and dictionary lookups, and inference (`predict.py`) is unchanged: fixed prompt, one greedy completion, 128 tokens, starter parser.

**Probe results that shaped the design** (frozen base, 12 training A * B - C questions, 8 samples each):

* Zero-shot the base solves ~1% of A * B - C samples, so round 0 keeps v1's few-shot demos (with demos: 55/96).
* A forced "split this factor" plan line hurts (18/96 vs 55/96), so idea 2 only **adds** first-factor samples.
* With hints, many "correct" traces are fabricated (e.g. `23 * 67 = 1486` copied from the hint): the hinted-trace guard rejects them.
* Idea 4: the base never wrote A * B - C digit by digit (0/214) and was less accurate with the digit demo (17/118), so round 0 uses half digit-level demos and half v1 demos, and digit-level traces are preferred rather than required. The first layout tried (plan line + "x 10" shifts) needed 140 tokens for 98 * 99 - 99, over the 128 limit; the chosen layout needs 111.

**Run on Kaggle:** one notebook per zip (`Project2_Kaggle_Variant.ipynb`), GPU T4 x2, Save & Run All (Commit), about 3 h.
Outputs: `submission_<variant>.csv`, `artifacts_<variant>.zip`, and `results/variant_summary.md`, which compares with v1 on validation.

---

# Deep Learning Project 2: Qwen2.5-0.5B-Instruct + LoRA + GRPO (Kaggle "GPU T4 x2" edition)

Maximise exact-match accuracy on integer arithmetic with at most 1M trainable parameters, using LoRA + GRPO.
This version is built to run **unattended overnight on Kaggle's free 2× T4 GPUs**.

## How to run on Kaggle (summary)

1. kaggle.com → **Create → New Dataset**, upload `project2_t4x2.zip`, and name it e.g. `dlp2-code`. Kaggle unzips it.
2. **Create → New Notebook → File → Import Notebook**, then choose `Project2_Kaggle_T4x2.ipynb`.
3. In the notebook's right panel:
   - **Add Input** → your `dlp2-code` dataset
   - **Settings → Accelerator: GPU T4 x2**
   - **Internet: On** (needs a phone-verified Kaggle account)
4. **Save Version → Save & Run All (Commit) → Save.** You can then close the browser. It takes about 6–9 h.
5. Afterwards, open the notebook → **Output** tab and download `submission.csv` and `artifacts.zip`.

## Method

| Stage                 | Script                  | What it does                                                                                                                                                                                                   |
| --------------------- | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Orchestration         | `run_t4x2.py`         | Two parallel lanes (one per GPU), skip-if-done, 11 h deadline, time-boxed GRPO                                                                                                                                 |
| Baselines             | `starter/baseline.py` | Unchanged starter code: frozen base model and the supplied 150-step GRPO baseline                                                                                                                              |
| Self-generated traces | `rft.py`              | The model samples step-by-step traces for **training** questions. A trace is kept only if the parsed answer equals the provided label (rejection sampling / STaR). Also records per-question pass rates. |
| SFT warm start        | `sft.py`              | LoRA SFT on the kept traces (loss on completion tokens only, gradient accumulation). Two rounds.                                                                                                               |
| GRPO                  | `grpo.py`             | TRL `GRPOTrainer` from the SFT adapter: G = 8, T = 1.0, 128 tokens, 64 completions per step, shaped reward, β = 0, BNPO loss without std scaling, pass-rate-weighted questions. Saves every 50 steps.       |
| Selection             | `eval_checkpoints.py` | Greedy validation accuracy for every checkpoint; the best one is copied to `best_adapter`.                                                                                                                   |
| Inference             | `predict.py`          | **Exact submission script**: one greedy completion, ≤128 new tokens, fixed prompt, unmodified starter parser                                                                                            |
| Analysis              | `analyze.py`          | Accuracy tables, reward and zero-variance curves, SFT loss, examples                                                                                                                                           |

### T4-specific configuration

* **Precision:** fp16 (T4, compute capability 7.5, has no bf16). Base weights are fp16; the LoRA weights stay fp32 so the fp16 gradient scaler works (as in the starter).
* **GRPO:** `per_device_batch 8 × grad_accum 8` = 64 completions (8 prompts × G = 8) per update. All 64 are generated in one batch; the loss runs 8 sequences at a time. Peak memory is far below 16 GB, so no gradient checkpointing is needed (it would slow things down).
* **SFT:** an update batch of 32 with micro-batches of 8, which avoids the logits-memory spike from the 152K-token vocabulary.
* **Sampling:** 256 sequences per `generate()` call.
* **Two GPUs:** independent processes pinned with `CUDA_VISIBLE_DEVICES`, not distributed training. Lane A (sampling → SFT → main GRPO) is the critical path; lane B runs the baselines and ablations alongside it.

### Key design decisions (for the report)

* **Zero-variance groups** (all G samples get equal reward, so there's no gradient). We address them with G = 8 and T = 1.0, by focusing on questions the SFT model solves only sometimes (weights: mixed ×2, never-solved ×1, always-solved ×0.25), and with a shaped reward: 1.0 if correct; 0.1 + 0.3·(fraction of right-aligned digits correct) if well formatted but wrong; 0 otherwise. `frac_reward_zero_std` is plotted.
* **Reasoning format:** one operation per line, with multiplications split into tens and ones.
* **SFT warm start without extra data:** the traces come from the model itself and are filtered only by the provided training labels.
* **LoRA `attn4_mlp1`:** rank 4 on q/k/v/o and rank 1 on gate/up/down in all 24 layers, for **955,392** parameters.
* **Prompt:** chosen among a few wordings by zero-shot validation accuracy of the frozen model. The first wording made it answer in LaTeX and `\boxed{}`, scoring 0%; the chosen one scores 57.8% on a 90-question subset.
* **Decoding:** Qwen's shipped repetition penalty is reset to 1.0 (pure greedy argmax, matching GRPO sampling).
* **KL β = 0:** with PEFT, TRL's KL reference is the adapter-disabled base model, not the SFT model.

## Compliance

* Base model frozen. The LoRA parameter count is printed and asserted ≤ 1,000,000.
* Training data: `train.csv` only. Validation is used only for evaluation and checkpoint selection; the test set only for the final prediction.
* No generated labelled problems, no external data, no calculator at inference. Fixed few-shot demos (made up, checked to be absent from all splits) are used only to bootstrap round-0 sampling.
* Submission: single greedy completion, ≤128 tokens, fixed prompt (no id or difficulty), fixed parser (`reward.py`, unchanged).

## Running elsewhere

`python run_t4x2.py` works on any machine with 1 or 2 NVIDIA GPUs; with one GPU the lanes run one after the other.
`python run_t4x2.py --smoke` is a tiny end-to-end test that takes minutes. `FORCE_FP16=1` reproduces the T4 fp16 path on bf16 GPUs.
Seeds: sampling 0/1/2, SFT 42, GRPO 42.
