"""Builds Project2_Kaggle_TargetAB.ipynb (run: python make_ab_notebook.py)."""
import json

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': s.strip('\n')})


md(r'''
# Project 2: A/B test, more GRPO practice on the failing template `A * B − C` (Kaggle, GPU T4 ×2)

All remaining errors of the main model are on `A * B − C` (2-digit × 2-digit − 2-digit).

**Arm A (already trained): the main run.** GRPO from the SFT adapter, with questions weighted by pass rate.

**Arm B (trained here): identical, except `A * B − C` training questions get ×2 weight**
- that template's share of GRPO practice rises from about 38% to about 55%;
- nothing else changes: same SFT start, shaped reward, G = 8, T = 1.0, lr 3e-5, 500-step cosine schedule.

Arm B runs with **two seeds, 42 and 43, one per GPU**. All arms are compared at **checkpoint 350**, fixed in advance. The comparison is paired, question by question on the 300 validation questions: `A*B−C` correct / 50, others / 250, and answers fixed or broken relative to arm A.

**Inputs (right panel → Add Input):**
1. The code dataset, **new version** from the latest `project2_t4x2.zip`.
2. **Your main-run notebook output**, which provides `runs/sft/adapter`, `gen/rft_r2.stats.json` and `runs/grpo/checkpoint-350`.

**Settings:** GPU T4 x2, Internet On → **Save Version → Save & Run All (Commit)**.
''')

md('## 0. Setup: code, main-run results, libraries')
code(r'''
import os, sys, shutil, subprocess, glob, json, zipfile
from pathlib import Path
WORK = Path('/kaggle/working/dlp2') if Path('/kaggle').exists() else Path('.').resolve()
if Path('/kaggle').exists():
    # code: the input folder with target_ab.py that is a dataset (no runs/ inside), not a notebook output
    hits = [Path(h).parent for h in glob.glob('/kaggle/input/**/target_ab.py', recursive=True)]
    code_dirs = [h for h in hits if not (h / 'runs').exists()]
    assert code_dirs or hits, 'Add the NEW version of the code dataset (it must contain target_ab.py)'
    src = (code_dirs or hits)[0]
    shutil.copytree(src, WORK, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('runs', 'gen', 'results', 'exp', 'logs', 'figs'))
    print('code from', src)
    # main-run results (every input folder that holds runs/sft/adapter)
    prev = sorted({Path(h).parents[3] for h in
                   glob.glob('/kaggle/input/**/runs/sft/adapter/adapter_config.json', recursive=True)})
    assert prev, 'Add your MAIN-RUN notebook output as an input (runs/sft/adapter not found)'
    for d in prev:
        for sub in ['runs', 'gen', 'results']:
            if (d / sub).exists():
                shutil.copytree(d / sub, WORK / sub, dirs_exist_ok=True)
        print('restored main-run results from', d)
    os.chdir(WORK)
for f in ['runs/sft/adapter', 'gen/rft_r2.stats.json', 'runs/grpo/checkpoint-350',
          'runs/grpo/stats.json', 'results/final_val.metrics.json']:
    print(f'{"ok     " if Path(f).exists() else "MISSING"} {f}')
if Path('runs/grpo/stats.json').exists():
    s = json.loads(Path('runs/grpo/stats.json').read_text())
    print(f"main run: {s['steps_completed']} GRPO steps, {s['seconds'] / s['steps_completed']:.0f} s/step on {s['gpu']}")
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=False)
''')

md(r'''
## 1. Settings
If `runs/grpo/checkpoint-350` is MISSING above (for example, the main run stopped before step 350), arm A is retrained automatically with seed 42. That takes one GPU.
''')
code(r'''
W_TARGET     = 2.0        # weight multiplier for A * B - C training questions
SEEDS        = [42, 43]   # arm B seeds (one per GPU)
STEPS        = 500        # scheduler horizon, same as the main run
COMPARE_STEP = 350        # checkpoint compared, fixed in advance
HOURS        = 11.0
''')

md('## 2. Run (training on both GPUs, then validation + test predictions, then the paired table)')
code(r'''
cmd = [sys.executable, '-u', 'target_ab.py', '--w_target', str(W_TARGET), '--seeds', *map(str, SEEDS),
       '--steps', str(STEPS), '--compare_step', str(COMPARE_STEP), '--hours', str(HOURS)]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
print('exit code', p.wait())
''')

md(r'''
## 3. Result
**Decision rule (set before seeing results):** switch to arm B only if **every** B seed has Net > 0, i.e. fixes more answers than it breaks relative to arm A. Otherwise keep the current submission and report "no measurable gain" as a controlled variation.

With 50 target questions, one question is 2 points on that template and 0.33 points overall.
''')
code(r'''
print(Path('results/target_ab.md').read_text() if Path('results/target_ab.md').exists() else 'no result yet')
for seed in SEEDS:   # where B's failures on the target template are, if any
    f = Path(f'results/ab_tgtB_s{seed}_val.jsonl')
    if f.exists():
        bad = [r for r in map(json.loads, f.read_text().splitlines()) if not r['correct']]
        print(f'\nB s{seed}: {len(bad)} wrong on validation')
        for r in bad[:6]:
            print(f"--- {r['expression']} (gold {r['gold']}, predicted {r['prediction']})\n{r['completion']}")
''')

md(r'''
## 4. Files to download (Output tab)
- `ab_results.zip`: the table, all predictions, B's adapters at the compared step, and the logs.
- `submission_tgtB_s42.csv` / `submission_tgtB_s43.csv`: test predictions of each B seed. **Upload one to Kaggle only if the decision rule says B wins**, and pick the seed with the higher Net.
''')
code(r'''
out = Path('/kaggle/working') if Path('/kaggle').exists() else Path('.')
for seed in SEEDS:
    f = Path(f'results/submission_tgtB_s{seed}.csv')
    if f.exists():
        shutil.copy(f, out / f.name)
with zipfile.ZipFile(out / 'ab_results.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for pattern in ['results/target_ab.*', 'results/ab_*', 'results/submission_tgtB_*', 'logs/ab_*',
                    f'runs/tgtB_s*/checkpoint-{COMPARE_STEP}/*', 'runs/tgtB_s*/stats.json',
                    'runs/tgtB_s*/history.json', '*.py']:
        for f in glob.glob(pattern):
            if Path(f).is_file():
                z.write(f)
print(sorted(p.name for p in out.glob('*.csv')), '| ab_results.zip',
      f"{(out / 'ab_results.zip').stat().st_size / 1e6:.1f} MB")
''')

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': True,
                              'isGpuEnabled': True}},
      'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'c{i:02d}'
    c['source'] = [l + '\n' for l in c['source'].split('\n')]
    c['source'][-1] = c['source'][-1].rstrip('\n')
with open('Project2_Kaggle_TargetAB.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('wrote Project2_Kaggle_TargetAB.ipynb with', len(cells), 'cells')
