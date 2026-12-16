"""Builds Project2_Compact.ipynb (run: python make_notebook.py). The same notebook runs on
Kaggle (GPU T4 x2, both GPUs used) and on Colab (any single GPU, e.g. A100)."""
import json

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': s.strip('\n')})


md(r'''
# Deep Learning Project 2: script-trace variant (compact format)

1. A short script writes a worked solution for each of the **1800 training questions** and keeps it only if its final value equals the training label. The instructor approved using these for SFT and in the GRPO reward. **Compact format**: `66-41=25` for A±B, `17*9=153` for A×B, two lines for A+B×C and (A−B)×C, and four lines for A×B−C (`57*7=399 / 57*9=513 / 3990+513=4503 / 4503-22=4481`).
2. **SFT** (fresh LoRA, 955,392 params, 2 epochs) on the solutions of **2/3 of the training questions** (1200, stratified by template).
3. **GRPO** on the **other 600 training questions** (not seen in SFT), 500 steps, 8 prompts × 8 samples per step, with a step reward: 0.70 correct answer + 0.28 × (fraction of the script's steps written) + 0.02 valid FINAL line.
4. Checkpoint selection on validation, then a **single greedy prediction** per test question with the model only (no Python arithmetic at inference).

**Kaggle:** Accelerator **GPU T4 ×2**, Internet **on**, add the uploaded code as a dataset, then **Save Version → Save & Run All (Commit)**. It takes about 2 h.
**Colab:** pick a GPU runtime, then Runtime → Run all. The code zip is read from Google Drive (`MyDrive/dlp2_compact.zip`) or uploaded.
''')

md('## 0. Setup: find the code, install the pinned libraries')
code(r'''
import os, sys, shutil, subprocess, glob, json, zipfile
from pathlib import Path
KAGGLE = Path('/kaggle/input').exists()
if KAGGLE:
    hits = glob.glob('/kaggle/input/**/run_script.py', recursive=True)
    assert len(hits) == 1, f'Attach exactly ONE copy of the script-variant code dataset (found: {hits})'
    WORK = Path('/kaggle/working/dlp2')
    shutil.copytree(Path(hits[0]).parent, WORK, dirs_exist_ok=True)   # /kaggle/input is read-only
else:                                                                # Colab
    WORK = Path('/content/dlp2')
    if not (WORK / 'run_script.py').exists():
        src = None
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            hits = glob.glob('/content/drive/MyDrive/**/dlp2_compact.zip', recursive=True)
            src = hits[0] if hits else None
        except Exception as e:
            print('Drive not used:', e)
        if src is None:
            from google.colab import files
            print('Upload dlp2_compact.zip')
            src = next(k for k in files.upload() if k.endswith('.zip'))
        with zipfile.ZipFile(src) as z:
            z.extractall(WORK)
        inner = glob.glob(str(WORK / '**/run_script.py'), recursive=True)[0]
        if Path(inner).parent != WORK:                                # zip had a top folder
            for f in Path(inner).parent.iterdir():
                shutil.move(str(f), WORK / f.name)
os.chdir(WORK)
print('code in:', os.getcwd())
print('variant:', Path('variant.json').read_text())
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=False)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
''')

md(r'''
## 1. Run the whole pipeline
Progress lines look like `[ 12.3 min] DONE sft in 4.1 min`. Each step's full output is in `logs/<step>.log`. Re-running this cell skips finished steps.
''')
code(r'''
p = subprocess.Popen([sys.executable, '-u', 'run_script.py'], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
print('exit code', p.wait())
''')

md('## 2. Results (submit only if validation is above 298/300, the current submission)')
code(r'''
print(Path('results/variant_summary.md').read_text() if Path('results/variant_summary.md').exists() else 'no summary')
for name, f in [('SFT', 'runs/sft/stats.json'), ('GRPO', 'runs/grpo/stats.json')]:
    if Path(f).exists():
        s = json.loads(Path(f).read_text())
        print(f"{name}: trainable params = {s['trainable_parameters']:,} | time = {s['seconds']/60:.1f} min"
              + (f" | steps = {s['steps_completed']} | reward = {s['reward']}" if 'steps_completed' in s else ''))
''')

md('## 3. Submission files and artifacts (Kaggle: **Output** tab of this version; Colab: downloaded + copied to Drive)')
code(r'''
import csv
out_dir = Path('/kaggle/working') if KAGGLE else Path('/content')
ids = [r['id'] for r in csv.DictReader(open('data/test.csv'))]
for src, dst in [('submission.csv', 'submission_compact.csv'), ('submission_sft.csv', 'submission_compact_sft.csv')]:
    if Path(src).exists():
        sub = list(csv.DictReader(open(src)))
        assert [r['id'] for r in sub] == ids, f'{src}: ids do not match test.csv'
        print(f'{dst}: {len(sub)} rows, invalid (-999999): {sum(r["answer"] == "-999999" for r in sub)}')
        shutil.copy(src, out_dir / dst)
if Path('runs/grpo/best_adapter').exists():
    shutil.copytree('runs/grpo/best_adapter', 'final_adapter', dirs_exist_ok=True)
dest = out_dir / 'artifacts_compact.zip'
with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for pattern in ['*.py', '*.md', '*.txt', '*.json', '*.ipynb', 'submission*.csv', 'submission*.jsonl',
                    'final_adapter/*', 'results/*', 'logs/*', 'gen/*.stats.json', 'gen/*.summary.json',
                    'gen/script_sft.jsonl', 'runs/*/stats.json', 'runs/*/history.json',
                    'runs/*/checkpoint_eval.json', 'runs/sft/adapter/*']:
        for f in glob.glob(pattern):
            if Path(f).is_file():
                z.write(f)
print(dest, f'{dest.stat().st_size/1e6:.1f} MB')
if not KAGGLE:
    if Path('/content/drive/MyDrive').exists():
        for f in ['artifacts_compact.zip', 'submission_compact.csv', 'submission_compact_sft.csv']:
            if (out_dir / f).exists():
                shutil.copy(out_dir / f, '/content/drive/MyDrive/')
    from google.colab import files
    for f in ['submission_compact.csv', 'submission_compact_sft.csv', 'artifacts_compact.zip']:
        if (out_dir / f).exists():
            files.download(str(out_dir / f))
''')

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': True, 'isGpuEnabled': True},
                   'accelerator': 'GPU'},
      'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'c{i:02d}'
    c['source'] = [l + '\n' for l in c['source'].split('\n')]
    c['source'][-1] = c['source'][-1].rstrip('\n')
with open('Project2_Compact.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('wrote Project2_Compact.ipynb with', len(cells), 'cells')
