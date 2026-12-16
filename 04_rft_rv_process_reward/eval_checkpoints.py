"""Evaluate every saved checkpoint of a GRPO run on the VALIDATION set (greedy, same
prompt/parser as predict.py) and copy the best one to <run>/best_adapter.
Validation is used only for model selection, never for training.

  python eval_checkpoints.py --run runs/grpo
  python eval_checkpoints.py --run runs/grpo --shard 0 --num_shards 2   # half the checkpoints
  python eval_checkpoints.py --run runs/grpo --merge --num_shards 2     # pick best, copy
"""
import argparse
import re
import shutil
from pathlib import Path

from common import (DATA, accuracy_report, generate, load_base, messages, parse_answer,
                    read_csv, save_json)


def main(a):
    from peft import PeftModel
    run = Path(a.run)
    ckpts = sorted(run.glob('checkpoint-*'), key=lambda p: int(re.findall(r'\d+', p.name)[-1]))
    if (run / 'adapter').exists():
        ckpts.append(run / 'adapter')
    if a.merge:
        return pick(run, a)
    # skip the final adapter if it duplicates the last checkpoint (same weights)
    import json
    st = run / 'stats.json'
    if st.exists() and (run / f"checkpoint-{json.loads(st.read_text())['steps_completed']}").exists():
        ckpts = [c for c in ckpts if c.name != 'adapter']
    ckpts = ckpts[a.shard::a.num_shards]
    rows = read_csv(a.data)
    if a.limit:
        rows = rows[:a.limit]
    results = []
    for c in ckpts:
        base, tok, _ = load_base()        # fresh base model for every checkpoint
        model = PeftModel.from_pretrained(base, str(c))
        model.eval()
        texts = [x[0] for x in generate(model, tok, [messages(r['expression']) for r in rows],
                                        batch=a.batch, progress=False)]
        rep = accuracy_report(rows, [parse_answer(t) for t in texts])
        results.append({'checkpoint': str(c), 'step': int(re.findall(r'\d+', c.name)[-1])
                        if c.name != 'adapter' else 10**9,
                        **{k: rep[k]['acc'] for k in ['all', 'easy', 'medium', 'hard']},
                        'report': rep})
        print(f'{c.name:>18}: all {rep["all"]["acc"]:.2%} | easy {rep["easy"]["acc"]:.2%} | '
              f'medium {rep["medium"]["acc"]:.2%} | hard {rep["hard"]["acc"]:.2%}', flush=True)
        del model, base
    save_json(run / f'checkpoint_eval.part{a.shard}.json', {'results': results})
    if a.num_shards == 1:
        pick(run, a)


def pick(run, a):
    import json
    from transformers import AutoTokenizer
    from common import MODEL
    results = []
    for k in range(a.num_shards):
        results += json.loads((run / f'checkpoint_eval.part{k}.json').read_text())['results']
    results.sort(key=lambda r: r['step'])
    best = max(results, key=lambda r: (r['all'], r['step']))          # ties -> later ckpt
    for r in results:
        print(f"{Path(r['checkpoint']).name:>18}: all {r['all']:.2%} | hard {r['hard']:.2%}")
    print(f"BEST: {best['checkpoint']} ({best['all']:.2%})")
    dst = run / 'best_adapter'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(best['checkpoint'], dst,
                    ignore=shutil.ignore_patterns('optimizer.pt', 'scheduler.pt', 'rng_state*',
                                                  'trainer_state.json', 'training_args.bin'))
    AutoTokenizer.from_pretrained(MODEL).save_pretrained(str(dst))
    save_json(run / 'checkpoint_eval.json', {'results': results, 'best': best})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--data', default=str(DATA / 'validation.csv'))
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num_shards', type=int, default=1)
    p.add_argument('--merge', action='store_true')
    main(p.parse_args())
