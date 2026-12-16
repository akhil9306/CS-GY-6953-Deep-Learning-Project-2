"""Rejection-sampling fine-tuning data (STaR / RFT style self-distillation), zero-shot.

Phase 1 (plain): the current model (frozen base in round 0, base + SFT adapter later) samples
  several traces per TRAINING question. A trace is a candidate only if the starter parser
  extracts the training label from it.
Phase 2 (idea 1, answer-conditioned): questions that still have fewer than --keep accepted
  traces are sampled again with the training label shown as a hint (traces.hint_plan).
  The hint is training-only: kept traces are stored without it and SFT pairs them with the
  ordinary question-only prompt.
Candidates are then filtered/ranked by traces.trace_score (idea 2: label-bank verification;
idea 4: digit-level format). Every kept token was written by the model; no value is computed
by Python. Per-question pass rates (phase 1, plain prompt) go to <out>.stats.json for grpo.py.

  python rft.py --samples 16 --out gen/rft_r0.jsonl --shard 0 --num_shards 2   # one GPU's half
  python rft.py --merge --num_shards 2 --out gen/rft_r0.jsonl                  # join halves
  (with one GPU: --shard 0 --num_shards 1, then --merge --num_shards 1)
"""
import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from common import (DATA, IDEAS, INVALID, VARIANT, fewshot_messages, generate,
                    load_with_adapter, messages, parse_answer, read_csv, save_json)
from traces import hint_plan, sampling_plan, trace_score


def run_jobs(model, tok, jobs, a):
    """jobs: [(row_index, prompt_messages, k)] -> {row_index: [completions]}"""
    out = defaultdict(list)
    by_k = defaultdict(list)
    for j in jobs:
        by_k[j[2]].append(j)
    for k, js in sorted(by_k.items()):
        comps = generate(model, tok, [m for _, m, _ in js], batch=a.batch, sample=True, n=k,
                         temperature=a.temperature, top_p=a.top_p)
        for (i, _, _), cs in zip(js, comps):
            out[i] += cs
    return out


def select(row, comps, hinted, why):
    """Distinct correct traces that pass trace_score, best first."""
    gold = int(row['answer'])
    scored = []
    for c in sorted({c.strip() for c in comps if parse_answer(c) == gold}, key=len):
        s = trace_score(row, c, hinted)
        if s is None:
            why['rejected_hint' if hinted else 'rejected_plain'] += 1
            continue
        scored.append((s, c))
    if 2 in IDEAS or 4 in IDEAS:
        scored.sort(key=lambda x: x[0], reverse=True)
    else:
        random.shuffle(scored)                       # v1 behaviour
    return scored


def main(a):
    import torch
    from transformers import set_seed
    set_seed(a.seed + 1000 * a.shard)
    random.seed(a.seed + 1000 * a.shard)
    model, tok, _ = load_with_adapter(a.adapter)
    model.eval()
    rows = read_csv(a.data)
    if a.limit:
        rows = rows[:a.limit]
    rows = rows[a.shard::a.num_shards]
    fs = a.fewshot if a.fewshot is not None else not a.adapter     # v1: demos only in round 0
    print(f'Variant {VARIANT}; shard {a.shard}/{a.num_shards}: {len(rows)} questions; '
          f'{a.samples} plain samples (plain prompt only={a.plain}), '
          f'{a.hint_samples} answer-conditioned samples for weak questions; few-shot={fs}; adapter={a.adapter}')
    start = time.monotonic()

    jobs = []
    for i, r in enumerate(rows):
        plan = ([(fewshot_messages(r['expression']) if fs else messages(r['expression']), a.samples)]
                if a.plain else sampling_plan(r, a.samples, fs))
        jobs += [(i, m, k) for m, k in plan if k]
    plain = run_jobs(model, tok, jobs, a)

    why = Counter()
    kept, stats, chosen = [], {}, {}
    for i, r in enumerate(rows):
        gold = int(r['answer'])
        cs = plain[i]
        preds = [parse_answer(c) for c in cs]
        stats[r['id']] = {'correct': sum(p == gold for p in preds), 'n': len(cs),
                          'invalid': sum(p == INVALID for p in preds), 'difficulty': r['difficulty']}
        chosen[i] = [(s, c, 'plain') for s, c in select(r, cs, False, why)[:a.keep]]

    weak = [i for i in chosen if len(chosen[i]) < a.keep] if a.hint_samples and a.keep else []
    if weak:
        print(f'Answer-conditioned sampling for {len(weak)} weak questions', flush=True)
        jobs = [(i, m, k) for i in weak for m, k in hint_plan(rows[i], a.hint_samples, fs) if k]
        hinted = run_jobs(model, tok, jobs, a)
        for i in weak:
            have = {c for _, c, _ in chosen[i]}
            extra = [(s, c, 'hint') for s, c in select(rows[i], hinted[i], True, why) if c not in have]
            chosen[i] += extra[:a.keep - len(chosen[i])]
            why['weak_rescued'] += bool(extra)

    for i, r in enumerate(rows):
        for s, c, src in chosen[i]:
            kept.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'],
                         'answer': int(r['answer']), 'completion': c, 'source': src,
                         'score': list(s)})
            why[f'kept_{src}'] += 1
            why['kept_digit_level'] += bool(s[0] > 0) if 4 in IDEAS else 0
            why['kept_verified'] += bool(s[1] > 0) if 2 in IDEAS else 0
        why[f'covered_{r["difficulty"]}'] += bool(chosen[i])
        why[f'questions_{r["difficulty"]}'] += 1
        why[f'correct_{r["difficulty"]}'] += stats[r['id']]['correct']
        why[f'samples_{r["difficulty"]}'] += stats[r['id']]['n']
    why['weak_questions'] = len(weak)

    out = Path(f'{a.out}.part{a.shard}')          # always parts; --merge joins them
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(json.dumps(k) + '\n' for k in kept))
    save_json(str(out) + '.stats.json', stats)
    save_json(str(out) + '.summary.json', dict(why))
    print(f'Done in {time.monotonic() - start:.0f}s; peak mem '
          f'{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
    report(why)
    print(f'Kept {len(kept)} traces -> {out}')


def report(why):
    for d in ['easy', 'medium', 'hard']:
        if why.get(f'questions_{d}'):
            print(f'{d:>7}: plain sample accuracy {why[f"correct_{d}"] / why[f"samples_{d}"]:.1%}, '
                  f'questions with >=1 kept trace {why[f"covered_{d}"] / why[f"questions_{d}"]:.1%}')
    print('counts:', {k: v for k, v in sorted(why.items()) if not k.startswith(('correct_', 'samples_'))})


def merge(a):
    """Join the per-GPU parts into <out>, <out minus .jsonl>.stats.json and .summary.json."""
    out = Path(a.out)
    kept, stats, why = [], {}, Counter()
    for k in range(a.num_shards):
        part = f'{a.out}.part{k}'
        kept += Path(part).read_text().splitlines(keepends=True)
        stats.update(json.loads(Path(part + '.stats.json').read_text()))
        why.update(json.loads(Path(part + '.summary.json').read_text()))
    out.write_text(''.join(kept))
    save_json(out.with_suffix('.summary.json'), dict(why))
    save_json(out.with_suffix('.stats.json'), stats)      # written last: marks the step done
    report(why)
    print(f'Merged {a.num_shards} parts: {len(kept)} traces -> {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=str(DATA / 'train.csv'))
    p.add_argument('--adapter', default=None)
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--hint_samples', type=int, default=None,
                   help='answer-conditioned samples per weak question (default 16 with idea 1, else 0)')
    p.add_argument('--fewshot', type=lambda s: s.lower() == 'true', default=None,
                   help='default: true without adapter (round 0), false with adapter')
    p.add_argument('--plain', action='store_true', help='only the inference prompt (pass-rate stats)')
    p.add_argument('--keep', type=int, default=2, help='max accepted traces per question')
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top_p', type=float, default=0.95)
    p.add_argument('--batch', type=int, default=512, help='sequences per generate() call')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num_shards', type=int, default=1)
    p.add_argument('--merge', action='store_true')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    if args.hint_samples is None:
        args.hint_samples = 16 if 1 in IDEAS else 0
    merge(args) if args.merge else main(args)
