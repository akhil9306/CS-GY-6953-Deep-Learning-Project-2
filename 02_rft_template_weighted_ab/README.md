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
* **Clip range:** with one update per generated batch (`num_iterations = 1`) the probability ratio is exactly 1, so PPO clipping has no effect. `mu2` tests two updates per batch.

## Compliance

* Base model frozen. The LoRA parameter count is printed and asserted ≤ 1,000,000.
* Training data: `train.csv` only. Validation is used only for evaluation and checkpoint selection; the test set only for the final prediction.
* No generated labelled problems, no external data, no calculator at inference. Fixed few-shot demos (made up, checked to be absent from all splits) are used only to bootstrap round-0 sampling.
* Submission: single greedy completion, ≤128 tokens, fixed prompt (no id or difficulty), fixed parser (`reward.py`, unchanged).

## Controlled experiments after the main run (`experiments.py`, `Project2_Kaggle_Experiments.ipynb`)

Every experiment changes **one** setting of the reference recipe `ref` (= the main GRPO recipe), starts from
the same SFT adapter and runs the same number of GRPO steps (200). All checkpoints are scored on validation,
and test predictions are written for the best one. Seeds `ref`, `ref_s2`, `ref_s3` measure run-to-run noise.

| Group                             | Experiments                                                                                                                                            |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Reward                            | `rw_starter` (1 / 0.1 / 0), `rw_binary` (1 / 0), `rw_lenpen` (shaped, with a penalty on long correct answers)                                    |
| Loss                              | `loss_grpo`, `loss_drgrpo`, `scale_std` (divide by the group std), `mu2` (2 updates per batch, so the PPO clip is active), `kl004`           |
| Optimizer                         | `lr1e-5`, `lr1e-4`, `const_lr`, `adam_b2_099`, `opt_adafactor`, `opt_rmsprop`                                                              |
| Sampling / data                   | `g4`, `g16`, `temp07`, `temp12`, `uniform`, `hard_x2`, `curriculum`                                                                      |
| LoRA (own SFT on the same traces) | `lora_qv8`, `lora_all_r1`, `lora_attn2_mlp1`, `lora_attn7`, `lora_mlp2`, `lora_attn1_mlp2`, `lora_ref`, `lora_alpha1`, `lora_alpha4` |
| Continue from the final model     | `cont_hard`, `cont_hard_x2`: GRPO on the final model's own unsolved or mixed questions (G = 16, lr 1e-5)                                           |

`python experiments.py --list` shows the catalogue, `--session 1|2|3` runs a suggested queue, and `--summary` writes
`results/experiments_table.md` and `figs/exp_<group>.png`. Finished experiments are skipped, so later sessions continue the queue.

## Running elsewhere

`python run_t4x2.py` works on any machine with 1 or 2 NVIDIA GPUs; with one GPU the lanes run one after the other.
`python run_t4x2.py --smoke` is a tiny end-to-end test that takes minutes. `FORCE_FP16=1` reproduces the T4 fp16 path on bf16 GPUs.
Seeds: sampling 0/1/2, SFT 42, GRPO 42.
