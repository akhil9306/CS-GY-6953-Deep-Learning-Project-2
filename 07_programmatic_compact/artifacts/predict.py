"""EXACT inference script used for validation and for the Kaggle submission.

Rules it follows: one greedy completion per question, at most 128 new tokens,
the fixed prompt template from common.messages (never conditioned on id/difficulty),
the unmodified starter parser, no calculator / Python arithmetic on the answer.

  python predict.py --adapter runs/final/adapter --data data/validation.csv --output results/final_val.csv
  python predict.py --adapter runs/final/adapter --data data/test.csv --output submission.csv
  python predict.py --data data/validation.csv --output results/base_val.csv   # frozen base model
"""
import argparse
import csv
import json
import time
from pathlib import Path

from common import (accuracy_report, count_lora, generate, load_with_adapter, messages,
                    parse_answer, print_report, read_csv, save_json)


def main(a):
    import torch
    model, tok, _ = load_with_adapter(a.adapter)
    model.eval()
    model.config.use_cache = True
    print(f'Adapter: {a.adapter or "(none: frozen base model)"}; '
          f'LoRA (trainable) parameters: {count_lora(model):,}')
    rows = read_csv(a.data)
    if a.limit:
        rows = rows[:a.limit]
    start = time.monotonic()
    texts = [c[0] for c in generate(model, tok, [messages(r['expression']) for r in rows],
                                    batch=a.batch, sample=False, progress=False)]
    preds = [parse_answer(t) for t in texts]
    print(f'Inference: {len(rows)} questions in {time.monotonic() - start:.0f}s '
          f'on {torch.cuda.get_device_name()}')

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer'])
        w.writeheader()
        w.writerows({'id': r['id'], 'answer': p} for r, p in zip(rows, preds))
    with out.with_suffix('.jsonl').open('w') as f:
        for r, t, p in zip(rows, texts, preds):
            rec = {'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'],
                   'completion': t, 'prediction': p}
            if 'answer' in r:
                rec['gold'] = int(r['answer'])
                rec['correct'] = p == int(r['answer'])
            f.write(json.dumps(rec) + '\n')
    if rows and 'answer' in rows[0]:
        rep = accuracy_report(rows, preds)
        print_report(rep, f'{a.adapter or "base"} on {Path(a.data).name}')
        save_json(out.with_suffix('.metrics.json'), rep)
    print(f'Saved {len(preds)} predictions to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/validation.csv')
    p.add_argument('--adapter', default=None)
    p.add_argument('--output', default='predictions.csv')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--limit', type=int, default=0)
    main(p.parse_args())
