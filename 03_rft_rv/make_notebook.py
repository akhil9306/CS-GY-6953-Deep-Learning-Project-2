"""Builds Project2_Kaggle_Variant.ipynb (run: python make_notebook.py). The same notebook works
for every variant: which ideas are on is read from variant.json in the uploaded code."""
import json

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': s.strip('\n')})


md(r'''
# Deep Learning Project 2: variant run (Kaggle, GPU T4 ×2)

The v1 pipeline with some of these ideas switched on (`variant.json` in the uploaded code says which):

1. **Answer-conditioned self-distillation:** questions with too few correct traces are sampled again with the training label as a hint. The hint is removed for SFT.
2. **Bidirectional decomposition + label-bank verification:** A×B−C also gets samples that split the other factor. Products are checked against the `N * N` training labels; contradicting traces are dropped and verified traces preferred.
3. **Process-based GRPO reward:** 0.80 for a correct answer, 0.08 + 0.08 for label-verified partial products, 0.04 for a valid FINAL line.
4. **Digit-level multiplication format**, with a new inference prompt.

**Run it with "Save Version → Save & Run All (Commit)".** It takes about 3 h; both GPUs share the sampling and checkpoint selection.
''')

md('## 0. Setup: find the uploaded code, install the pinned libraries')
code(r'''
import os, sys, shutil, subprocess, glob, json
from pathlib import Path
if Path('/kaggle').exists():
    hits = glob.glob('/kaggle/input/**/variant.json', recursive=True)
    assert len(hits) == 1, f'Attach exactly ONE variant code dataset (found: {hits})'
    src = Path(hits[0]).parent
    WORK = Path('/kaggle/working/dlp2')
    shutil.copytree(src, WORK, dirs_exist_ok=True)     # /kaggle/input is read-only
    os.chdir(WORK)
print('code from:', os.getcwd())
print('VARIANT:', json.loads(Path('variant.json').read_text()))
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=False)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
''')

md(r'''
## 1. Run the whole pipeline
Progress lines look like `[ 123.4 min] DONE sft in 5.3 min`. Each step's full output is in `logs/<step>.log`.
''')
code(r'''
HOURS      = 11.0      # hard budget for this cell (Kaggle limit is 12 h per session)
GRPO_STEPS = 500       # same as v1
LR         = 3e-5

cmd = [sys.executable, '-u', 'run_t4x2.py', '--hours', str(HOURS), '--grpo_steps', str(GRPO_STEPS),
       '--lr', str(LR)]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
print('exit code', p.wait())
''')

md('## 2. Results (compare with v1: 298/300 on validation)')
code(r'''
print(Path('results/variant_summary.md').read_text() if Path('results/variant_summary.md').exists() else 'no summary')
for name, f in [('SFT (final)', 'runs/sft/stats.json'), ('GRPO', 'runs/grpo/stats.json')]:
    if Path(f).exists():
        s = json.loads(Path(f).read_text())
        print(f"{name}: trainable params = {s['trainable_parameters']:,} | time = {s['seconds']/60:.1f} min"
              + (f" | steps = {s['steps_completed']} | reward = {s['reward']}" if 'steps_completed' in s else ''))
''')

md('## 3. Submission file and artifacts (download from the **Output** tab of this version)')
code(r'''
import csv, zipfile
name = json.loads(Path('variant.json').read_text())['name']
if Path('submission.csv').exists():
    sub = list(csv.DictReader(open('submission.csv')))
    ids = [r['id'] for r in csv.DictReader(open('data/test.csv'))]
    assert [r['id'] for r in sub] == ids, 'ids do not match test.csv'
    print('submission rows:', len(sub), '| invalid (-999999):', sum(r['answer'] == '-999999' for r in sub))
    out_dir = Path('/kaggle/working') if Path('/kaggle').exists() else Path('.')
    shutil.copy('submission.csv', out_dir / f'submission_{name}.csv')
if Path('runs/grpo/best_adapter').exists():
    shutil.copytree('runs/grpo/best_adapter', 'final_adapter', dirs_exist_ok=True)
dest = f'/kaggle/working/artifacts_{name}.zip' if Path('/kaggle').exists() else f'artifacts_{name}.zip'
with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for pattern in ['*.py', '*.md', '*.txt', '*.json', '*.ipynb', 'submission.csv', 'submission.jsonl',
                    'final_adapter/*', 'results/*', 'logs/*', 'gen/*.stats.json', 'gen/*.summary.json',
                    'gen/rft_r0.jsonl', 'gen/rft_r1.jsonl',
                    'runs/*/stats.json', 'runs/*/history.json', 'runs/*/checkpoint_eval.json',
                    'runs/sft/adapter/*']:
        for f in glob.glob(pattern):
            if Path(f).is_file():
                z.write(f)
print(dest, f'{Path(dest).stat().st_size/1e6:.1f} MB')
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
with open('Project2_Kaggle_Variant.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('wrote Project2_Kaggle_Variant.ipynb with', len(cells), 'cells')
