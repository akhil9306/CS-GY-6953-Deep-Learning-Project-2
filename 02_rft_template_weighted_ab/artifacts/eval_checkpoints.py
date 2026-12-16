"""Evaluate every saved checkpoint of a GRPO run on the VALIDATION set (greedy, same
prompt/parser as predict.py) and copy the best one to <run>/best_adapter.
Validation is used only for model selection, never for training.

  python eval_checkpoints.py --run runs/grpo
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
    done = None
    if (run / 'stats.json').exists():
        import json
        done = json.loads((run / 'stats.json').read_text()).get('steps_completed')
    if (run / 'adapter').exists() and not (run / f'checkpoint-{done}').exists():
        ckpts.append(run / 'adapter')          # final weights, unless already saved as a checkpoint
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
        results.append({'checkpoint': str(c), **{k: rep[k]['acc'] for k in
                                                 ['all', 'easy', 'medium', 'hard']},
                        'report': rep})
        print(f'{c.name:>18}: all {rep["all"]["acc"]:.2%} | easy {rep["easy"]["acc"]:.2%} | '
              f'medium {rep["medium"]["acc"]:.2%} | hard {rep["hard"]["acc"]:.2%}', flush=True)
        del model, base
    best = max(results, key=lambda r: (r['all'], results.index(r)))   # ties -> later ckpt
    print(f'BEST: {best}')
    dst = run / 'best_adapter'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(best['checkpoint'], dst,
                    ignore=shutil.ignore_patterns('optimizer.pt', 'scheduler.pt', 'rng_state*',
                                                  'trainer_state.json', 'training_args.bin'))
    tok.save_pretrained(str(dst))
    save_json(run / 'checkpoint_eval.json', {'results': results, 'best': best})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--data', default=str(DATA / 'validation.csv'))
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--limit', type=int, default=0)
    main(p.parse_args())
