"""A/B test: does GRPO improve if it practises the failing template (A * B - C) more often?

  Arm A = the main run (runs/grpo): pass-rate weighting only.            (already trained)
  Arm B = identical GRPO, but A * B - C training rows get weight x w_target (default 2).

Both arms start from the same SFT adapter (runs/sft/adapter) and pass rates (gen/rft_r2.stats.json),
use the same 500-step cosine schedule, and are compared at ONE checkpoint fixed in advance
(step 350). Arm B runs with two seeds, one per GPU. The comparison is paired per validation
question: target correct / 50, others / 250, and answers fixed / broken relative to arm A.

    python target_ab.py                          # two B seeds (42, 43) on two GPUs
    python target_ab.py --smoke                  # tiny end-to-end test
"""
import argparse
import json
import os
import threading
import time
from pathlib import Path

from run_t4x2 import ROOT, Pipeline, detect_gpus

A_RUN = 'runs/grpo'


def is_target(expr):
    import re
    return re.fullmatch(r'\d+ \* \d+ - \d+', expr.strip()) is not None


class AB(Pipeline):
    def __init__(self, a):
        super().__init__(a)
        self.jobs, self.jlock = [], threading.Lock()

    def ckpt(self, run):
        """The predeclared comparison checkpoint, else the latest one (flagged)."""
        c = ROOT / run / f'checkpoint-{self.a.compare_step}'
        if c.exists():
            return str(c.relative_to(ROOT)), True
        cs = sorted((ROOT / run).glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
        return (str(cs[-1].relative_to(ROOT)), False) if cs else (None, False)

    def train(self, gpu, name, seed, w_target):
        a = self.a
        budget = max(5, self.left() - a.reserve_min)
        return self.step(f'GPU{gpu}', gpu, f'ab_{name}', [
            'grpo.py', '--output', f'runs/{name}', '--init_adapter', 'runs/sft/adapter',
            '--pass_stats', 'gen/rft_r2.stats.json', '--reward', 'shaped', '--steps', a.steps,
            '--lr', a.lr, '--num_generations', 8, '--temperature', 1.0, '--beta', 0.0,
            '--per_device_batch', 8, '--grad_accum', 2 if a.smoke else 8,
            '--save_steps', a.save_steps, '--w_target', w_target, '--seed', seed,
            '--time_budget_min', f'{budget:.0f}'], done=f'runs/{name}/stats.json')

    def worker(self, gpu):
        while True:
            with self.jlock:
                if not self.jobs:
                    return
                job = self.jobs.pop(0)
            job(gpu)

    def parallel(self, gpus, jobs):
        self.jobs = list(jobs)
        ts = [threading.Thread(target=self.worker, args=(g,)) for g in gpus]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    def run_all(self, gpus):
        a = self.a
        lim = ['--limit', 30] if a.smoke else []
        tlim = ['--limit', 10] if a.smoke else []
        self.say('-', f'GPUs {gpus}; arm B seeds {a.seeds}, w_target {a.w_target}; {a.steps}-step schedule, '
                      f'compared at step {a.compare_step}; deadline {a.hours:.1f} h')
        for f in ['runs/sft/adapter', 'gen/rft_r2.stats.json', f'{A_RUN}/checkpoint-{a.compare_step}']:
            self.say('-', f'{"found  " if (ROOT / f).exists() else "MISSING"} {f}')
        assert (ROOT / 'runs/sft/adapter').exists() and (ROOT / 'gen/rft_r2.stats.json').exists(), \
            'add the main run output as an input (runs/sft/adapter and gen/rft_r2.stats.json are needed)'
        self.step('-', gpus[0], 'ab_tests', ['tests.py'])

        # 1) training: arm B seeds (+ arm A seed 42 if the main run's checkpoint is not available)
        arms = {}
        if not (ROOT / A_RUN / f'checkpoint-{a.compare_step}').exists():
            self.say('-', 'Main-run checkpoint not found: arm A (seed 42) is trained too.')
            arms['A s42'] = ('tgtA_s42', 42, 1.0)
        else:
            arms['A s42 (main run)'] = (A_RUN.split('/')[-1], 42, None)
        for s in a.seeds:
            arms[f'B s{s}'] = (f'tgtB_s{s}', s, a.w_target)
        train_jobs = [lambda g, n=n, s=s, w=w: self.train(g, n, s, w)
                      for n, s, w in arms.values() if w is not None]
        self.parallel(gpus, train_jobs)

        # 2) greedy validation predictions at the comparison checkpoint (+ test for B arms)
        picked = {}
        for label, (name, _, _) in arms.items():
            c, exact = self.ckpt(f'runs/{name}')
            if c:
                picked[label] = (name, c, exact)
            else:
                self.say('-', f'{label}: no checkpoint found, left out')
        eval_jobs = []
        for label, (name, c, _) in picked.items():
            eval_jobs.append(lambda g, n=name, c=c: self.step(
                f'GPU{g}', g, f'ab_val_{n}', ['predict.py', '--adapter', c, '--data', 'data/validation.csv',
                                               '--output', f'results/ab_{n}_val.csv', *lim],
                done=f'results/ab_{n}_val.metrics.json', show_tail=3))
            if label.startswith('B'):
                eval_jobs.append(lambda g, n=name, c=c: self.step(
                    f'GPU{g}', g, f'ab_test_{n}', ['predict.py', '--adapter', c, '--data', 'data/test.csv',
                                                    '--output', f'results/submission_{n}.csv', *tlim],
                    done=f'results/submission_{n}.csv'))
        self.parallel(gpus, eval_jobs)
        report(a, picked)
        self.say('-', f'ALL DONE in {(time.time() - self.t0) / 60:.1f} min. Failed: {self.failed or "none"}')


def report(a, picked):
    preds = {}
    for label, (name, c, exact) in picked.items():
        f = ROOT / f'results/ab_{name}_val.jsonl'
        if f.exists():
            preds[label] = ({r['id']: r for r in map(json.loads, f.read_text().splitlines())}, c, exact)
    base = next((k for k in preds if k.startswith('A')), None)
    lines = [f'# A * B - C weighting x{a.w_target}: paired comparison on validation (checkpoint {a.compare_step})', '',
             '| Arm | Checkpoint | A*B-C correct | Other templates | Total | Fixed vs A | Broken vs A | Net |',
             '|---|---|---|---|---|---|---|---|']
    out = {}
    for label, (pr, c, exact) in preds.items():
        tgt = [r for r in pr.values() if is_target(r['expression'])]
        oth = [r for r in pr.values() if not is_target(r['expression'])]
        t, o = sum(r['correct'] for r in tgt), sum(r['correct'] for r in oth)
        fixed = broke = 0
        if base and label != base:
            A = preds[base][0]
            fixed = sum(pr[i]['correct'] and not A[i]['correct'] for i in pr if i in A)
            broke = sum(A[i]['correct'] and not pr[i]['correct'] for i in pr if i in A)
        name = Path(c).parent.name + '/' + Path(c).name + ('' if exact else ' (latest: step not reached)')
        lines.append(f'| {label} | {name} | {t}/{len(tgt)} | {o}/{len(oth)} | {t + o}/{len(pr)} | '
                     f'{fixed if label != base else "-"} | {broke if label != base else "-"} | '
                     f'{fixed - broke if label != base else "-"} |')
        out[label] = {'checkpoint': c, 'exact_step': exact, 'target': t, 'target_n': len(tgt),
                      'others': o, 'others_n': len(oth), 'fixed': fixed, 'broken': broke}
    shares = []
    for label, (name, _, _) in picked.items():
        st = ROOT / f'runs/{name}/stats.json'
        if st.exists():
            b = json.loads(st.read_text()).get('buckets', {})
            if 'target_share' in b:
                shares.append(f'- {label}: A*B-C = {b["target_share"]:.1%} of the GRPO pool, '
                              f'{b["target_distinct"]} distinct questions, '
                              f'{json.loads(st.read_text())["steps_completed"]} steps completed')
    lines += ['', 'Training exposure:'] + (shares or ['- (main run: logged only by the new grpo.py)'])
    lines += ['', 'Decision rule: switch to B only if every B seed has Net > 0 and fixes more A*B-C '
                  'questions than it breaks elsewhere. Otherwise keep the current submission.']
    text = '\n'.join(lines)
    print(text)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/target_ab.md').write_text(text + '\n', encoding='utf-8')
    (ROOT / 'results/target_ab.json').write_text(json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    p.add_argument('--w_target', type=float, default=2.0)
    p.add_argument('--steps', type=int, default=500, help='scheduler horizon (same as the main run)')
    p.add_argument('--compare_step', type=int, default=350, help='checkpoint compared, fixed in advance')
    p.add_argument('--save_steps', type=int, default=50)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--hours', type=float, default=11.0)
    p.add_argument('--reserve_min', type=float, default=40, help='kept for the evaluations at the end')
    p.add_argument('--gpus', default='')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if a.smoke:
        a.steps, a.compare_step, a.save_steps = 4, 2, 2
    os.chdir(ROOT)
    gpus = [int(g) for g in a.gpus.split(',')] if a.gpus else detect_gpus()
    AB(a).run_all(gpus)


if __name__ == '__main__':
    main()
