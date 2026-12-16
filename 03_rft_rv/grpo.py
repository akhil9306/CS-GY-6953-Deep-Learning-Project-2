"""LoRA + GRPO training with TRL (0.18.1).

What the trainer does per optimizer step (with the defaults below):
  1. takes P = generation_batch_size / G prompts and samples G completions for each
     (temperature T, max 128 new tokens) with the current policy;
  2. scores every completion with the reward function (parsed answer vs. training label);
  3. computes the group-relative advantage A_i = R_i - mean(R_group)
     (divided by the group std when --scale_rewards true, as in the original GRPO);
  4. maximises the clipped surrogate  min(rho*A, clip(rho, 1-eps, 1+eps_high)*A)
     averaged over completion tokens (loss_type), minus beta * KL(policy || reference).
     With num_iterations = 1 every update is on-policy (rho = 1), so this reduces to a
     REINFORCE-style policy gradient with a group baseline.
Groups whose rewards are all equal contribute zero gradient, so we (a) pick training
questions with intermediate pass rates, (b) use G = 8 and temperature 1.0, and
(c) optionally use a shaped reward that separates wrong answers.

Examples:
  python grpo.py --output runs/grpo --init_adapter runs/sft/adapter --pass_stats gen/rft_r2.stats.json
  python grpo.py --output runs/grpo_noSFT --lora attn4_mlp1            # GRPO from the base model
"""
import argparse
import dataclasses
import json
import random
import time
from pathlib import Path

from common import (CAP, DATA, MAX_NEW_TOKENS, count_trainable, expected_params, load_base,
                    lora_config, messages, read_csv, save_json, upcast_trainable)
from rewards import REWARDS


def select_rows(rows, a):
    """Re-weight training questions by the current model's pass rate (from rft.py)."""
    if not a.pass_stats:
        return rows, {}
    stats = json.loads(Path(a.pass_stats).read_text())
    rng = random.Random(a.seed)
    out, counts = [], {'mixed': 0, 'never': 0, 'always': 0}
    for r in rows:
        s = stats.get(r['id'])
        rate = s['correct'] / s['n'] if s else 0.5
        if rate == 0:
            kind, w = 'never', a.w_never
        elif rate == 1:
            kind, w = 'always', a.w_always
        else:
            kind, w = 'mixed', a.w_mixed
        reps = int(w) + (rng.random() < w - int(w))      # fractional weight = keep prob.
        counts[kind] += 1
        out += [dict(r, pass_rate=rate)] * reps
    print(f'Pass-rate buckets (questions): {counts}; GRPO dataset size after weighting: {len(out)}')
    return out, counts


def main(a):
    import torch
    from datasets import Dataset
    from peft import PeftModel, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed)
    model, tok, bf16 = load_base()
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        print(f'Continuing from adapter {a.init_adapter}')
        if a.beta > 0:
            print('NOTE: with PEFT the KL reference is the adapter-disabled BASE model, '
                  'not the SFT model.')
    else:
        model = get_peft_model(model, lora_config(a.lora))
        print(f'Fresh LoRA preset {a.lora} (expected {expected_params(a.lora):,} params)')
    upcast_trainable(model)
    n = count_trainable(model)
    print(f'Trainable parameters: {n:,} (cap {CAP:,})')
    assert 0 < n <= CAP

    rows = read_csv(a.data)
    rows, buckets = select_rows(rows, a)
    if a.curriculum:                       # easy -> hard (by pass rate, then difficulty)
        order = {'easy': 0, 'medium': 1, 'hard': 2}
        rng = random.Random(a.seed)
        rng.shuffle(rows)
        rows.sort(key=lambda r: (-r.get('pass_rate', 0.5), order[r['difficulty']]))
    else:
        random.Random(a.seed).shuffle(rows)
    ds = Dataset.from_list([{'prompt': messages(r['expression']), 'answer': int(r['answer']),
                             'expression': r['expression']} for r in rows])

    gen_batch = a.per_device_batch * a.grad_accum
    assert gen_batch % a.num_generations == 0
    wanted = dict(
        output_dir=a.output, max_steps=a.steps, per_device_train_batch_size=a.per_device_batch,
        gradient_accumulation_steps=a.grad_accum, num_generations=a.num_generations,
        max_prompt_length=256, max_completion_length=a.max_completion,
        learning_rate=a.lr, lr_scheduler_type=a.scheduler, warmup_ratio=a.warmup_ratio,
        weight_decay=0.0, max_grad_norm=1.0,
        temperature=a.temperature, top_p=1.0, top_k=None, repetition_penalty=1.0,
        beta=a.beta, loss_type=a.loss_type, scale_rewards=a.scale_rewards,
        epsilon=0.2, epsilon_high=a.epsilon_high, num_iterations=1,
        mask_truncated_completions=False, shuffle_dataset=not a.curriculum,
        bf16=bf16, fp16=not bf16,
        gradient_checkpointing=a.grad_ckpt,
        gradient_checkpointing_kwargs={'use_reentrant': False} if a.grad_ckpt else None,
        use_vllm=False, logging_steps=a.log_steps,
        save_strategy='steps' if a.save_steps else 'no', save_steps=a.save_steps or 500,
        save_only_model=True, report_to='none', remove_unused_columns=False, seed=a.seed,
        data_seed=a.seed)
    valid = {f.name for f in dataclasses.fields(GRPOConfig)}
    dropped = sorted(set(wanted) - valid)
    if dropped:
        print(f'WARNING: GRPOConfig in this TRL version ignores: {dropped}')
    cfg = GRPOConfig(**{k: v for k, v in wanted.items() if k in valid})
    print(f'{gen_batch // a.num_generations} prompts x G={a.num_generations} = {gen_batch} '
          f'completions per optimizer step; {a.steps} steps')

    from transformers import TrainerCallback

    class TimeBudget(TrainerCallback):
        """Stop cleanly (and save) when the wall-clock budget is used up."""
        def __init__(self, minutes):
            self.deadline = time.monotonic() + minutes * 60

        def on_step_end(self, args, state, control, **kwargs):
            if time.monotonic() > self.deadline:
                print(f'Time budget reached at step {state.global_step}: stopping early.', flush=True)
                control.should_training_stop = True
                control.should_save = bool(a.save_steps)
            return control

    callbacks = [TimeBudget(a.time_budget_min)] if a.time_budget_min > 0 else []
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok,
                          reward_funcs=REWARDS[a.reward], train_dataset=ds, callbacks=callbacks)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    out = Path(a.output)
    trainer.save_model(str(out / 'adapter'))
    tok.save_pretrained(str(out / 'adapter'))
    save_json(out / 'history.json', trainer.state.log_history)
    stats = {'stage': 'grpo', 'trainable_parameters': n, 'seconds': time.monotonic() - start,
             'steps_completed': trainer.state.global_step,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
             'gpu': torch.cuda.get_device_name(), 'buckets': buckets, **vars(a)}
    save_json(out / 'stats.json', stats)
    print(stats)


if __name__ == '__main__':
    b = lambda s: s.lower() in ('1', 'true', 'yes')
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=str(DATA / 'train.csv'))
    p.add_argument('--output', required=True)
    p.add_argument('--init_adapter', default=None, help='SFT adapter to continue from')
    p.add_argument('--lora', default='attn4_mlp1', help='preset used when no --init_adapter')
    p.add_argument('--pass_stats', default=None, help='*.stats.json from rft.py')
    p.add_argument('--w_mixed', type=float, default=2.0)
    p.add_argument('--w_never', type=float, default=1.0)
    p.add_argument('--w_always', type=float, default=0.25)
    p.add_argument('--curriculum', type=b, default=False)
    p.add_argument('--reward', choices=list(REWARDS), default='shaped')
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--num_generations', type=int, default=8)
    p.add_argument('--per_device_batch', type=int, default=16)
    p.add_argument('--grad_accum', type=int, default=4)
    p.add_argument('--max_completion', type=int, default=MAX_NEW_TOKENS)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--scheduler', default='cosine')
    p.add_argument('--warmup_ratio', type=float, default=0.05)
    p.add_argument('--beta', type=float, default=0.0)
    p.add_argument('--loss_type', default='bnpo', choices=['grpo', 'bnpo', 'dr_grpo'])
    p.add_argument('--scale_rewards', type=b, default=False)
    p.add_argument('--epsilon_high', type=float, default=0.28)
    p.add_argument('--grad_ckpt', type=b, default=False)
    p.add_argument('--log_steps', type=int, default=2)
    p.add_argument('--save_steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--time_budget_min', type=float, default=0,
                   help='stop training after this many minutes (0 = no limit)')
    main(p.parse_args())
