"""Controlled experiments on top of the finished main run (Kaggle "GPU T4 x2").

Every experiment changes ONE thing relative to the reference recipe `ref`, and runs the same
number of GRPO steps from the same starting point, so differences can be attributed to it.

  ref = GRPO from the main SFT adapter (runs/sft/adapter), pass-rate-weighted questions,
        shaped reward, G = 8, T = 1.0, beta = 0, BNPO loss, no std scaling,
        AdamW lr 3e-5 cosine, 8 prompts x 8 = 64 completions / step, --steps steps.

Kinds of experiment
  grpo : GRPO from the main SFT adapter with some settings changed.
  lora : NEW LoRA shape -> SFT on the same self-generated traces (gen/rft_r0 + rft_r1)
         -> SFT-only eval -> GRPO with ref settings. (The adapter shape cannot be changed
         after training, so these need their own SFT.)
  cont : continue GRPO from the FINAL model of the main run (runs/grpo/best_adapter), with
         questions reweighted by that model's own pass rates (aimed at the hard template).

Each experiment: GRPO (checkpoint every 50 steps) -> greedy validation accuracy of every
checkpoint -> best checkpoint -> test predictions (exp/<name>/submission.csv).
Two GPUs = two workers pulling from one queue. Finished experiments are skipped, so a
later session (with this session's output added as input) simply continues the queue.

    python experiments.py --run cont_hard ref ref_s2 rw_binary ...   # run these
    python experiments.py --list                                      # show the catalogue
    python experiments.py --summary                                   # table + plots only
    python experiments.py --smoke --run ref rw_binary lora_qv8 cont_hard   # tiny test
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

from run_t4x2 import ROOT, Pipeline, detect_gpus

# ------------------------------------------------------------------------------------------
# Reference GRPO settings (= the main run, apart from the number of steps)
# ------------------------------------------------------------------------------------------
REF = {'reward': 'shaped', 'lr': 3e-5, 'scheduler': 'cosine', 'num_generations': 8,
       'temperature': 1.0, 'beta': 0.0, 'loss_type': 'bnpo', 'scale_rewards': 'false',
       'optim': 'adamw_torch', 'adam_beta2': 0.999, 'num_iterations': 1,
       'w_mixed': 2.0, 'w_never': 1.0, 'w_always': 0.25, 'w_hard': 1.0, 'curriculum': 'false',
       'seed': 42}


def E(kind, group, desc, **over):
    return {'kind': kind, 'group': group, 'desc': desc, 'over': over}


EXPERIMENTS = {
    # --- reference and seed repeats (= the noise level; needed to judge every other row)
    'ref':        E('grpo', 'reference', 'reference recipe'),
    'ref_s2':     E('grpo', 'reference', 'reference, GRPO seed 2', seed=43),
    'ref_s3':     E('grpo', 'reference', 'reference, GRPO seed 3', seed=44),
    # --- reward design
    'rw_starter': E('grpo', 'reward', 'starter reward 1 / 0.1 / 0', reward='starter'),
    'rw_binary':  E('grpo', 'reward', 'binary reward 1 / 0', reward='binary'),
    'rw_lenpen':  E('grpo', 'reward', 'shaped + length penalty on correct answers', reward='shaped_len'),
    # --- loss / advantage normalisation
    'loss_grpo':  E('grpo', 'loss', "loss_type 'grpo' (per-sequence mean)", loss_type='grpo'),
    'loss_drgrpo': E('grpo', 'loss', "loss_type 'dr_grpo' (constant normaliser)", loss_type='dr_grpo'),
    'scale_std':  E('grpo', 'loss', 'advantages divided by group std (original GRPO)', scale_rewards='true'),
    'mu2':        E('grpo', 'loss', '2 updates per batch (PPO clip active)', num_iterations=2),
    'kl004':      E('grpo', 'loss', 'KL penalty beta = 0.04 (to the base model)', beta=0.04),
    # --- optimiser / schedule
    'lr1e-5':     E('grpo', 'optimizer', 'learning rate 1e-5', lr=1e-5),
    'lr1e-4':     E('grpo', 'optimizer', 'learning rate 1e-4', lr=1e-4),
    'const_lr':   E('grpo', 'optimizer', 'constant LR (with warm-up) instead of cosine', scheduler='constant_with_warmup'),
    'adam_b2_099': E('grpo', 'optimizer', 'AdamW beta2 = 0.99', adam_beta2=0.99),
    'opt_adafactor': E('grpo', 'optimizer', 'Adafactor instead of AdamW', optim='adafactor'),
    'opt_rmsprop': E('grpo', 'optimizer', 'RMSprop instead of AdamW', optim='rmsprop'),
    # --- sampling / data
    'g16':        E('grpo', 'sampling', 'G = 16 (4 prompts x 16 per step)', num_generations=16),
    'g4':         E('grpo', 'sampling', 'G = 4 (16 prompts x 4 per step)', num_generations=4),
    'temp07':     E('grpo', 'sampling', 'sampling temperature 0.7', temperature=0.7),
    'temp12':     E('grpo', 'sampling', 'sampling temperature 1.2', temperature=1.2),
    'uniform':    E('grpo', 'data', 'no pass-rate weighting (all questions equal)', w_mixed=1.0, w_never=1.0, w_always=1.0),
    'hard_x2':    E('grpo', 'data', 'hard training questions weighted x2', w_hard=2.0),
    'curriculum': E('grpo', 'data', 'curriculum: easy (high pass rate) first', curriculum='true'),
    # --- LoRA shape (own SFT on the same traces, then ref GRPO); main run = attn4_mlp1, 955,392
    'lora_qv8':   E('lora', 'lora', 'starter placement: q,v r=8 (540,672)', lora='starter_qv8'),
    'lora_all_r1': E('lora', 'lora', 'all 7 matrices r=1 (549,888)', lora='all_r1'),
    'lora_attn2_mlp1': E('lora', 'lora', 'attn r=2 + MLP r=1 (685,056)', lora='attn2_mlp1'),
    'lora_attn7': E('lora', 'lora', 'attention only r=7 (946,176)', lora='attn7'),
    'lora_mlp2':  E('lora', 'lora', 'MLP only r=2 (829,440)', lora='mlp2'),
    'lora_attn1_mlp2': E('lora', 'lora', 'attn r=1 + MLP r=2 (964,608)', lora='attn1_mlp2'),
    'lora_ref':   E('lora', 'lora', 'attn4_mlp1 re-trained (SFT seed control, 955,392)', lora='attn4_mlp1'),
    'lora_alpha1': E('lora', 'lora', 'attn4_mlp1 with alpha = r (half the scale)', lora='attn4_mlp1', alpha_ratio=1.0),
    'lora_alpha4': E('lora', 'lora', 'attn4_mlp1 with alpha = 4r (double the scale)', lora='attn4_mlp1', alpha_ratio=4.0),
    # --- continue from the final model, aimed at the remaining (hard) errors
    'cont_hard':  E('cont', 'continue', 'final model + GRPO on its own unsolved/mixed questions, '
                    'G=16, lr 1e-5', num_generations=16, lr=1e-5, w_mixed=3.0, w_never=1.0,
                    w_always=0.05),
    'cont_hard_x2': E('cont', 'continue', 'as cont_hard, plus hard rows x2', num_generations=16,
                      lr=1e-5, w_mixed=3.0, w_never=1.0, w_always=0.05, w_hard=2.0),
}

SESSIONS = {   # suggested queues for 11-hour Kaggle sessions (2 GPUs each)
    1: ['cont_hard', 'ref', 'ref_s2', 'rw_binary', 'rw_starter', 'rw_lenpen', 'scale_std',
        'loss_grpo', 'g16', 'lr1e-5'],
    2: ['lr1e-4', 'const_lr', 'opt_adafactor', 'adam_b2_099', 'mu2', 'kl004', 'temp07',
        'uniform', 'hard_x2', 'loss_drgrpo', 'curriculum'],
    3: ['lora_qv8', 'lora_mlp2', 'lora_attn7', 'lora_all_r1', 'lora_attn1_mlp2', 'lora_ref',
        'lora_alpha1', 'lora_alpha4', 'ref_s3'],
}
MAIN = {'sft': 'runs/sft/adapter', 'stats': 'gen/rft_r2.stats.json',
        'traces': ['gen/rft_r0.jsonl', 'gen/rft_r1.jsonl'], 'final': 'runs/grpo/best_adapter'}


def grpo_args(cfg):
    out = []
    for k, v in cfg.items():
        out += [f'--{k}', v]
    return out


class Runner(Pipeline):
    def __init__(self, a):
        super().__init__(a)
        self.queue = list(a.run)
        self.qlock = threading.Lock()
        self.spp = self._sec_per_step()

    def _sec_per_step(self):
        f = ROOT / 'runs/grpo/stats.json'
        if f.exists():
            s = json.loads(f.read_text())
            if s.get('steps_completed'):
                return s['seconds'] / s['steps_completed']
        return 40.0

    def estimate(self, e):
        """Minutes an experiment needs (GRPO + checkpoint evals + test predictions)."""
        f = {2: 0.75}.get(int(e['over'].get('num_iterations', 1)), 1.0)
        m = self.a.steps * self.spp * f / 60 + 4 * (self.a.steps // 50 + 1) + 8
        if e['kind'] == 'lora':
            m += 35
        if e['kind'] == 'cont':
            m += 25
        return m

    def experiment(self, gpu, name):
        a, e, lane = self.a, EXPERIMENTS[name], f'GPU{gpu}'
        d = f'exp/{name}'
        if (ROOT / d / 'summary.json').exists():
            self.say(lane, f'SKIP experiment {name} (already finished)')
            return
        lim = ['--limit', 30] if a.smoke else []
        cfg = {**REF, **{k: v for k, v in e['over'].items() if k not in ('lora', 'alpha_ratio')}}
        start = time.time()
        self.say(lane, f'=== EXPERIMENT {name}: {e["desc"]} (estimated {self.estimate(e):.0f} min)')
        init, stats = MAIN['sft'], MAIN['stats']
        if e['kind'] == 'lora':
            lora, ar = e['over']['lora'], e['over'].get('alpha_ratio', 2.0)
            if not all((ROOT / t).exists() for t in MAIN['traces']):
                self.say(lane, f'SKIP {name}: needs {MAIN["traces"]} from the main run')
                return
            if not (self.step(lane, gpu, f'{name}_sft', ['sft.py', '--data', *MAIN['traces'],
                              '--output', f'{d}/sft', '--lora', lora, '--alpha_ratio', ar,
                              *(['--epochs', 1] if a.smoke else [])], done=f'{d}/sft/stats.json')
                    and self.step(lane, gpu, f'{name}_sft_eval', ['predict.py', '--adapter', f'{d}/sft/adapter',
                                  '--data', 'data/validation.csv', '--output', f'{d}/sft_val.csv', *lim],
                                  done=f'{d}/sft_val.metrics.json', show_tail=6)):
                return
            init = f'{d}/sft/adapter'
        elif e['kind'] == 'cont':
            if not (ROOT / MAIN['final']).exists():
                self.say(lane, f'SKIP {name}: needs {MAIN["final"]} from the main run')
                return
            init = MAIN['final']
            if not self.step(lane, gpu, f'{name}_passrates', ['rft.py', '--adapter', init,
                             '--samples', 4 if a.smoke else 16, '--keep', 0, '--temperature', 1.0,
                             '--top_p', 1.0, '--batch', a.rft_batch, '--seed', 3,
                             '--out', f'{d}/pass.jsonl', *(['--limit', 24] if a.smoke else [])],
                             done=f'{d}/pass.stats.json', show_tail=4):
                return
            stats = f'{d}/pass.stats.json'
        if e['kind'] == 'lora':
            cfg['lora'] = e['over']['lora']             # recorded in stats.json
        budget = max(5, self.left() - a.reserve_min)
        ok = (self.step(lane, gpu, f'{name}_grpo', ['grpo.py', '--output', f'{d}/grpo', '--init_adapter', init,
                        '--pass_stats', stats, '--steps', a.steps, *grpo_args(cfg), *a.mem,
                        '--save_steps', a.save_steps, '--time_budget_min', f'{budget:.0f}'],
                        done=f'{d}/grpo/stats.json')
              and self.step(lane, gpu, f'{name}_ckpts', ['eval_checkpoints.py', '--run', f'{d}/grpo', *lim],
                            done=f'{d}/grpo/checkpoint_eval.json', show_tail=8)
              and self.step(lane, gpu, f'{name}_test', ['predict.py', '--adapter', f'{d}/grpo/best_adapter',
                            '--data', 'data/test.csv', '--output', f'{d}/submission.csv',
                            *(['--limit', 10] if a.smoke else [])], done=f'{d}/submission.csv'))
        if ok:
            self.write_summary(name, e, d, (time.time() - start) / 60)
            self.say(lane, f'=== FINISHED {name} in {(time.time() - start) / 60:.0f} min')

    def write_summary(self, name, e, d, minutes):
        ce = json.loads((ROOT / d / 'grpo/checkpoint_eval.json').read_text())
        st = json.loads((ROOT / d / 'grpo/stats.json').read_text())
        hist = json.loads((ROOT / d / 'grpo/history.json').read_text())
        tail = [h for h in hist if 'reward' in h][-20:]
        last = ce['results'][-1]
        out = {'name': name, **{k: e[k] for k in ('kind', 'group', 'desc')}, 'over': e['over'],
               'steps_planned': self.a.steps, 'steps_completed': st['steps_completed'],
               'trainable_parameters': st['trainable_parameters'], 'gpu': st['gpu'],
               'grpo_minutes': st['seconds'] / 60, 'total_minutes': minutes,
               'final': last, 'best': ce['best'],
               'reward_last20': sum(h['reward'] for h in tail) / max(1, len(tail)),
               'zero_std_last20': sum(h.get('frac_reward_zero_std', 0) for h in tail) / max(1, len(tail))}
        sv = ROOT / d / 'sft_val.metrics.json'
        if sv.exists():
            out['sft_only'] = json.loads(sv.read_text())['all']['acc']
        (ROOT / d / 'summary.json').write_text(json.dumps(out, indent=2))

    def worker(self, gpu):
        while True:
            with self.qlock:
                if not self.queue:
                    return
                name = self.queue.pop(0)
            e = EXPERIMENTS[name]
            if (ROOT / f'exp/{name}/summary.json').exists():
                self.say(f'GPU{gpu}', f'SKIP experiment {name} (already finished)')
                continue
            need = 3 if self.a.smoke else self.estimate(e)
            if self.left() - self.a.reserve_min < need:
                self.say(f'GPU{gpu}', f'SKIP experiment {name}: needs ~{need:.0f} min, '
                                      f'{self.left() - self.a.reserve_min:.0f} min left')
                continue
            try:
                self.experiment(gpu, name)
            except Exception as ex:          # one broken experiment must not stop the queue
                self.failed.append(name)
                self.say(f'GPU{gpu}', f'ERROR in {name}: {ex!r}')

    def run_all(self, gpus):
        unknown = [n for n in self.queue if n not in EXPERIMENTS]
        assert not unknown, f'unknown experiments {unknown}; see --list'
        self.say('-', f'GPUs {gpus}; {len(self.queue)} experiments queued; {self.a.steps} GRPO steps each; '
                      f'~{self.spp:.0f} s/step (from the main run); deadline {self.a.hours:.1f} h')
        for n, (k, v) in enumerate(MAIN.items()):
            ok = all((ROOT / p).exists() for p in (v if isinstance(v, list) else [v]))
            self.say('-', f'main-run input {k:>6}: {"found" if ok else "MISSING"} ({v})')
        self.step('-', gpus[0], 'exp_tests', ['tests.py'])
        threads = [threading.Thread(target=self.worker, args=(g,)) for g in gpus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        summary(self.a)
        self.say('-', f'ALL DONE in {(time.time() - self.t0) / 60:.1f} min. Failed: {self.failed or "none"}')


# ------------------------------------------------------------------------------------------
# Results table and plots
# ------------------------------------------------------------------------------------------
HARD2 = 'pattern: N * N - N'


def _acc(r, key):
    rep = r.get('report', {})
    return rep[key]['acc'] if key in rep else r.get(key)


def summary(a):
    rows = []
    for f in sorted((ROOT / 'exp').glob('*/summary.json')):
        rows.append(json.loads(f.read_text()))
    if not rows:
        print('No finished experiments yet.')
        return
    refs = [r['final']['all'] for r in rows if r['group'] == 'reference']
    ref_mean = sum(refs) / len(refs) if refs else None
    order = ['reference', 'reward', 'loss', 'optimizer', 'sampling', 'data', 'lora', 'continue']
    rows.sort(key=lambda r: (order.index(r['group']) if r['group'] in order else 99, r['name']))
    lines = ['| Experiment | Change vs ref | Params | Steps | SFT only | Val @ last step | '
             'Val best (step) | Easy | Medium | Hard | N*N-N | Diff last vs ref (pts) | Wrong (last) | Min |',
             '|' + '---|' * 14]
    for r in rows:
        fin, best = r['final'], r['best']
        step = Path(best['checkpoint']).name.replace('checkpoint-', '')
        n_val = fin.get('report', {}).get('all', {}).get('n', 300)
        n_wrong = f"{round((1 - fin['all']) * n_val)} / {n_val}"
        delta = f'{(fin["all"] - ref_mean) * 100:+.1f}' if ref_mean is not None else ''
        h2 = _acc(best, HARD2)
        sft = format(r['sft_only'], '.1%') if 'sft_only' in r else '-'
        h2 = format(h2, '.0%') if h2 is not None else '-'
        lines.append(
            f'| {r["name"]} | {r["desc"]} | {r["trainable_parameters"]:,} | '
            f'{r["steps_completed"]}/{r["steps_planned"]} | {sft} | {fin["all"]:.1%} | '
            f'{best["all"]:.1%} ({step}) | {best["easy"]:.1%} | {best["medium"]:.1%} | '
            f'{best["hard"]:.1%} | {h2} | {delta} | '
            f'{n_wrong} | {r["total_minutes"]:.0f} |')
    main = ROOT / 'results/final_val.metrics.json'
    if main.exists():
        m = json.loads(main.read_text())
        lines.append(f'| main run (500-step budget) | the submitted model | 955,392 | - | - | '
                     f'{m["all"]["acc"]:.1%} | - | {m["easy"]["acc"]:.1%} | {m["medium"]["acc"]:.1%} | '
                     f'{m["hard"]["acc"]:.1%} | {m.get(HARD2, {}).get("acc", 0):.0%} | | '
                     f'{round((1 - m["all"]["acc"]) * m["all"]["n"])} / {m["all"]["n"]} | |')
    table = '\n'.join(lines)
    note = ''
    if len(refs) >= 2:
        spread = (max(refs) - min(refs)) * 100
        note = (f'\nSeed noise: the reference runs span {spread:.1f} points ({len(refs)} seeds). '
                'Differences smaller than this are not evidence of an improvement.')
    print(table + note)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/experiments_table.md').write_text(table + note + '\n')
    # one reward-curve figure per group (reference run included for comparison)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import subprocess
    groups = {}
    for r in rows:
        groups.setdefault(r['group'], []).append(r['name'])
    for g, names in groups.items():
        if g == 'reference':
            continue
        runs = [f'{n}=exp/{n}/grpo' for n in (['ref'] if (ROOT / 'exp/ref/summary.json').exists() else []) + names][:6]
        subprocess.run([sys.executable, 'analyze.py', 'curves', '--runs', *runs,
                        '--out', f'figs/exp_{g}.png'], cwd=ROOT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', nargs='*', default=[], help='experiment names (see --list)')
    p.add_argument('--session', type=int, default=0, help='use a suggested queue (1, 2 or 3)')
    p.add_argument('--steps', type=int, default=200, help='GRPO steps per experiment')
    p.add_argument('--save_steps', type=int, default=50)
    p.add_argument('--hours', type=float, default=11.0)
    p.add_argument('--reserve_min', type=float, default=15)
    p.add_argument('--rft_batch', type=int, default=256)
    p.add_argument('--gpus', default='')
    p.add_argument('--list', action='store_true')
    p.add_argument('--summary', action='store_true')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    os.chdir(ROOT)
    if a.list:
        for n, e in EXPERIMENTS.items():
            print(f'{n:>16} [{e["kind"]:>4}, {e["group"]:>9}] {e["desc"]}')
        for k, v in SESSIONS.items():
            print(f'session {k}: {" ".join(v)}')
        return
    if a.summary:
        summary(a)
        return
    if a.session:
        a.run = SESSIONS[a.session] + [n for n in a.run if n not in SESSIONS[a.session]]
    if a.smoke:
        a.steps, a.save_steps = 4, 2
    a.mem = ['--per_device_batch', 8, '--grad_accum', 2 if a.smoke else 8]   # 64 completions/step
    gpus = [int(g) for g in a.gpus.split(',')] if a.gpus else detect_gpus()
    Runner(a).run_all(gpus)


if __name__ == '__main__':
    main()
