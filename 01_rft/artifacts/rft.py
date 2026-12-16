"""Rejection-sampling fine-tuning data (STaR / RFT style self-distillation).

The current model (frozen base with few-shot demos in round 0, or base + SFT adapter in
later rounds) samples several reasoning traces for each TRAINING question. A trace is
kept only if the starter parser extracts the provided training label from it. No
intermediate value is computed by Python; every kept token was written by the model.
This also records per-question pass rates, which grpo.py uses to pick useful questions.

Example:
  python rft.py --samples 16 --out gen/rft_r0.jsonl                       # round 0
  python rft.py --adapter runs/sft_r0/adapter --samples 8 --out gen/rft_r1.jsonl
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from common import (DATA, INVALID, fewshot_messages, generate, load_with_adapter, messages,
                    parse_answer, read_csv, save_json)


def main(a):
    import torch
    from transformers import set_seed
    set_seed(a.seed)
    random.seed(a.seed)
    model, tok, _ = load_with_adapter(a.adapter)
    model.eval()
    rows = read_csv(a.data)
    if a.limit:
        rows = rows[:a.limit]
    use_fewshot = a.fewshot if a.fewshot is not None else not a.adapter
    build = fewshot_messages if use_fewshot else messages
    print(f'Sampling {a.samples} traces x {len(rows)} questions; few-shot={use_fewshot}; '
          f'adapter={a.adapter}')
    start = time.monotonic()
    comps = generate(model, tok, [build(r['expression']) for r in rows], batch=a.batch,
                     sample=True, n=a.samples, temperature=a.temperature, top_p=a.top_p)

    kept, stats = [], {}
    cover, total = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for r, cs in zip(rows, comps):
        gold = int(r['answer'])
        preds = [parse_answer(c) for c in cs]
        good = sorted({c.strip() for c, p in zip(cs, preds) if p == gold}, key=len)
        stats[r['id']] = {'correct': sum(p == gold for p in preds), 'n': len(cs),
                          'invalid': sum(p == INVALID for p in preds),
                          'difficulty': r['difficulty']}
        random.shuffle(good)
        for c in good[:a.keep]:
            kept.append({'id': r['id'], 'expression': r['expression'],
                         'difficulty': r['difficulty'], 'answer': gold, 'completion': c})
        d = r['difficulty']
        cover[d][0] += bool(good); cover[d][1] += 1
        total[d][0] += stats[r['id']]['correct']; total[d][1] += len(cs)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(json.dumps(k) + '\n' for k in kept))
    save_json(out.with_suffix('.stats.json'), stats)
    print(f'Done in {time.monotonic() - start:.0f}s; peak mem '
          f'{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
    for d in ['easy', 'medium', 'hard']:
        if cover[d][1]:
            print(f'{d:>7}: sample accuracy {total[d][0] / total[d][1]:.1%}, '
                  f'questions with >=1 correct trace {cover[d][0] / cover[d][1]:.1%}')
    print(f'Kept {len(kept)} traces -> {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=str(DATA / 'train.csv'))
    p.add_argument('--adapter', default=None)
    p.add_argument('--fewshot', type=lambda s: s.lower() == 'true', default=None,
                   help='default: true without adapter, false with adapter')
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--keep', type=int, default=2, help='max distinct correct traces per question')
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top_p', type=float, default=0.95)
    p.add_argument('--batch', type=int, default=512, help='sequences per generate() call')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    main(p.parse_args())
