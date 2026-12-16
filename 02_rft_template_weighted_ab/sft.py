"""Optional SFT warm start on self-generated, label-filtered traces (from rft.py).

Loss is next-token cross-entropy on the completion tokens only (prompt masked).
Inputs are built as  prompt_ids + completion_ids + <|im_end|>, i.e. exactly the token
layout the model sees at generation time with the fixed prompt template.

Example:
  python sft.py --data gen/rft_r0.jsonl --output runs/sft_r0
  python sft.py --data gen/rft_r0.jsonl gen/rft_r1.jsonl --output runs/sft
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

from common import (CAP, count_trainable, expected_params, load_base, lora_config, messages,
                    render, save_json, upcast_trainable)


def build_examples(tok, rows, max_len):
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    ex = []
    for r in rows:
        p = tok(render(tok, messages(r['expression'])), add_special_tokens=False)['input_ids']
        c = tok(r['completion'], add_special_tokens=False)['input_ids'] + [eos]
        ids = (p + c)[:max_len]
        labels = ([-100] * len(p) + c)[:max_len]
        ex.append((ids, labels))
    return ex


def collate(batch, pad_id):
    import torch
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), pad_id)
    lab = torch.full((len(batch), L), -100)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for k, (i, l) in enumerate(batch):            # right padding for training
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids, att, lab


def main(a):
    import torch
    from peft import get_peft_model
    from transformers import get_cosine_schedule_with_warmup, set_seed
    set_seed(a.seed)
    random.seed(a.seed)
    model, tok, bf16 = load_base()
    # A100/L4/RTX30xx: bf16. T4/P100/V100: fp16 autocast + gradient scaling (adapters are fp32).
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=not bf16)
    model = get_peft_model(model, lora_config(a.lora, a.alpha_ratio))
    upcast_trainable(model)
    n = count_trainable(model)
    print(f'LoRA preset {a.lora}: trainable parameters = {n:,} '
          f'(expected {expected_params(a.lora):,}, cap {CAP:,})')
    assert 0 < n <= CAP

    rows = [json.loads(l) for f in a.data for l in Path(f).read_text().splitlines() if l.strip()]
    if a.max_per_question:
        random.shuffle(rows)
        seen, per_q, capped = set(), {}, []
        for r in rows:            # dedupe traces, at most N per question
            key = (r['id'], r['completion'])
            if key in seen or per_q.get(r['id'], 0) >= a.max_per_question:
                continue
            seen.add(key)
            per_q[r['id']] = per_q.get(r['id'], 0) + 1
            capped.append(r)
        rows = capped
    print(f'{len(rows)} SFT examples from {len({r["id"] for r in rows})} training questions')
    if not rows:
        raise SystemExit(f'No SFT examples found in {a.data}: check the rft.py output above '
                         '(it prints how many traces it kept).')
    ex = build_examples(tok, rows, a.max_len)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr,
                            weight_decay=0.0)
    steps = a.epochs * math.ceil(len(ex) / a.batch)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    model.train()
    model.config.use_cache = False
    log, step, start = [], 0, time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(a.epochs):
        random.shuffle(ex)
        for i in range(0, len(ex), a.batch):
            batch = ex[i:i + a.batch]
            chunks = [batch[j:j + a.micro_batch] for j in range(0, len(batch), a.micro_batch)]
            ntok = sum(sum(t != -100 for t in l) for _, l in batch)
            total = 0.0
            for chunk in chunks:          # gradient accumulation: same update, less memory
                ids, att, lab = (t.cuda() for t in collate(chunk, tok.pad_token_id))
                with torch.autocast('cuda', dtype=amp_dtype):
                    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
                    part = torch.nn.functional.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
                        ignore_index=-100, reduction='sum') / ntok
                scaler.scale(part).backward()
                total += part.item()
                del logits, part
            loss = torch.tensor(total)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            log.append({'step': step, 'epoch': ep + i / len(ex), 'loss': loss.item(),
                        'lr': sched.get_last_lr()[0]})
            if step % 10 == 0 or step == steps:
                print(f'step {step}/{steps}  epoch {ep}  loss {loss.item():.4f}', flush=True)

    out = Path(a.output)
    model.save_pretrained(str(out / 'adapter'))
    tok.save_pretrained(str(out / 'adapter'))
    save_json(out / 'history.json', log)
    stats = {'stage': 'sft', 'trainable_parameters': n, 'lora': a.lora, 'alpha_ratio': a.alpha_ratio, 'examples': len(ex),
             'epochs': a.epochs, 'lr': a.lr, 'batch': a.batch, 'micro_batch': a.micro_batch, 'seed': a.seed,
             'seconds': time.monotonic() - start,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
             'gpu': torch.cuda.get_device_name(), 'data': a.data}
    save_json(out / 'stats.json', stats)
    print(stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', nargs='+', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--lora', default='attn4_mlp1')
    p.add_argument('--alpha_ratio', type=float, default=2.0, help='LoRA alpha / r')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--micro_batch', type=int, default=8,
                   help='examples per forward/backward pass (memory); --batch is the update size')
    p.add_argument('--max_len', type=int, default=320)
    p.add_argument('--max_per_question', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    main(p.parse_args())
