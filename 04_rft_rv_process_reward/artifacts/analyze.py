"""Plots and tables for the report.

  python analyze.py curves  --runs "GRPO (SFT init)=runs/grpo" "GRPO (base init)=runs/grpo_nosft" --out figs/grpo_curves.png
  python analyze.py sftloss --runs "SFT=runs/sft" --out figs/sft_loss.png
  python analyze.py table   --metrics "Frozen base=results/base_val.metrics.json" "Final=results/final_val.metrics.json"
  python analyze.py examples --pred results/final_val.jsonl --k 3
  python analyze.py score   --pred starter/base_validation.csv --data data/validation.csv
"""
import argparse
import json
import random
from pathlib import Path

# Fixed categorical order (series keep their colour across figures).
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
TEXT, GRID = '#333333', '#e6e6e6'


def _pairs(items):
    return [tuple(s.rsplit('=', 1)) for s in items]


def _style(ax, title, ylabel):
    ax.set_title(title, loc='left', fontsize=11, color=TEXT)
    ax.set_xlabel('optimizer step', color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def smooth(y, k=5):
    out, acc = [], []
    for v in y:
        acc.append(v); acc = acc[-k:]
        out.append(sum(acc) / len(acc))
    return out


def curves(a):
    import matplotlib.pyplot as plt
    panels = [('reward', 'Mean sampled reward', 'reward'),
              ('frac_reward_zero_std', 'Groups with zero reward variance', 'fraction'),
              ('completions/mean_length', 'Mean completion length', 'tokens')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for i, (name, path) in enumerate(_pairs(a.runs)):
        hist = json.loads((Path(path) / 'history.json').read_text())
        for ax, (key, title, yl) in zip(axes, panels):
            pts = [(h['step'], h[key]) for h in hist if key in h]
            if not pts:
                continue
            x, y = zip(*pts)
            c = COLORS[i % len(COLORS)]
            ax.plot(x, y, color=c, alpha=0.25, linewidth=1)
            ax.plot(x, smooth(y), color=c, linewidth=2, label=name)
            _style(ax, title, yl)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f'saved {a.out}')
    plt.close(fig)


def sftloss(a):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for i, (name, path) in enumerate(_pairs(a.runs)):
        hist = json.loads((Path(path) / 'history.json').read_text())
        x, y = [h['step'] for h in hist], [h['loss'] for h in hist]
        ax.plot(x, y, color=COLORS[i], alpha=0.25, linewidth=1)
        ax.plot(x, smooth(y, 10), color=COLORS[i], linewidth=2, label=name)
    _style(ax, 'SFT loss (completion tokens)', 'cross-entropy')
    if len(a.runs) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f'saved {a.out}')
    plt.close(fig)


def table(a):
    print('| Model | Overall | Easy | Medium | Hard | Invalid |')
    print('|---|---|---|---|---|---|')
    for name, path in _pairs(a.metrics):
        if not Path(path).exists():
            print(f'| {name} | (missing {path}) | | | | |')
            continue
        m = json.loads(Path(path).read_text())
        print(f'| {name} | {m["all"]["acc"]:.1%} | {m["easy"]["acc"]:.1%} | '
              f'{m["medium"]["acc"]:.1%} | {m["hard"]["acc"]:.1%} | {m["invalid_format"]} |')


def score(a):
    """Metrics for any id,answer CSV (e.g. predictions from the starter baseline.py)."""
    from common import accuracy_report, print_report, read_csv, save_json
    gold = {r['id']: r for r in read_csv(a.data)}
    preds = read_csv(a.pred)
    rows = [gold[p['id']] for p in preds]
    rep = accuracy_report(rows, [int(p['answer']) for p in preds])
    print_report(rep, a.pred)
    save_json(a.out or str(Path(a.pred).with_suffix('.metrics.json')), rep)


def examples(a):
    recs = [json.loads(l) for l in Path(a.pred).read_text().splitlines()]
    rng = random.Random(0)
    for d in ['easy', 'medium', 'hard']:
        for ok in (True, False):
            pool = [r for r in recs if r['difficulty'] == d and r.get('correct') == ok]
            print(f'\n######## {d.upper()} - {"SUCCESS" if ok else "FAILURE"} '
                  f'({len(pool)} total)')
            for r in rng.sample(pool, min(a.k, len(pool))):
                print(f'--- {r["expression"]}  (gold {r["gold"]}, predicted {r["prediction"]})')
                print(r['completion'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('curves'); c.add_argument('--runs', nargs='+'); c.add_argument('--out', default='figs/grpo_curves.png')
    s = sub.add_parser('sftloss'); s.add_argument('--runs', nargs='+'); s.add_argument('--out', default='figs/sft_loss.png')
    t = sub.add_parser('table'); t.add_argument('--metrics', nargs='+')
    e = sub.add_parser('examples'); e.add_argument('--pred'); e.add_argument('--k', type=int, default=2)
    sc = sub.add_parser('score'); sc.add_argument('--pred'); sc.add_argument('--data', default='data/validation.csv'); sc.add_argument('--out', default=None)
    a = p.parse_args()
    {'curves': curves, 'sftloss': sftloss, 'table': table, 'examples': examples,
     'score': score}[a.cmd](a)
