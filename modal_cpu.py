"""Run PaySim checks on Modal CPU. No model or data processing runs on the submitting machine."""
import os
from pathlib import Path

import modal

app = modal.App('paysim-submission-checks')
root = Path(__file__).resolve().parent
image = (modal.Image.debian_slim(python_version='3.13')
         .apt_install('libgomp1')
         .pip_install('uv==0.9.18')
         .add_local_file(root / 'module5/requirements.txt', '/tmp/train.txt', copy=True)
         .add_local_file(root / 'deploy/requirements.txt', '/tmp/demo.txt', copy=True)
         .add_local_file(root / 'deploy/requirements-dev.txt', '/tmp/tests.txt', copy=True)
         .run_commands('uv venv /opt/train && uv pip install --python /opt/train/bin/python -r /tmp/train.txt',
                       'uv venv /opt/demo && uv pip install --python /opt/demo/bin/python -r /tmp/demo.txt -r /tmp/tests.txt')
         .env({'MPLBACKEND': 'Agg', 'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '4',
               'SCORE_LOG': '/dev/null', 'PYTHONUNBUFFERED': '1'}))

# Upload only project inputs, not local environments, previous runs or credentials.
if modal.is_local():
    for pattern in ('module/*.ipynb', 'module5/*.py', 'docs/figs/m5_*.png', 'artifacts/model/*.joblib',
                    'artifacts/model/model_config.json', 'artifacts/module5/*.csv',
                    'artifacts/module5/*.json', 'artifacts/module5/*.parquet', 'data_ready/metadata.json',
                    'data_ready/train_undersampled.parquet', 'data_ready/valid.parquet', 'data_ready/test.parquet',
                    'deploy/app/*.py', 'deploy/ui/*.py', 'deploy/ui/assets/logo.svg', 'deploy/tests/*.py',
                    'deploy/monitoring/*.py', 'deploy/monitoring/triggers.json', 'deploy/data/*_sample.parquet',
                    'deploy/artifacts/champion_model.joblib', 'deploy/artifacts/model_config.json'):
        for file in root.glob(pattern):
            image = image.add_local_file(file, '/project/' + file.relative_to(root).as_posix())
    for key, remote in [('PAYSIM_RAW', '/project/data/PS_20174392719_1491204439457_log.csv'),
                        ('PAYSIM_REFERENCE', '/reference.csv.gz')]:
        if os.getenv(key):
            image = image.add_local_file(Path(os.environ[key]).resolve(strict=True), remote)


@app.function(image=image, cpu=4, memory=24576, timeout=5400, retries=0)
def validate(rebuild: bool = False, train: bool = False):
    """Replay and refit by default. --rebuild adds raw data; --train also reruns model selection."""
    import hashlib
    import resource
    import subprocess
    import time

    os.chdir('/project')
    raw = Path('data/PS_20174392719_1491204439457_log.csv')
    if (rebuild or train) and not raw.is_file():
        raise ValueError('Set PAYSIM_RAW to the original PaySim CSV before invoking Modal')

    def run(*args, demo=False):
        env = '/opt/demo' if demo else '/opt/train'
        start = time.monotonic()
        print('+', *args, flush=True)
        subprocess.run([env + '/bin/python', *args], check=True, cwd='deploy' if demo else '.',
                       env={**os.environ, 'PATH': env + '/bin:' + os.environ['PATH'], 'VIRTUAL_ENV': env})
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        print(f'Finished in {time.monotonic()-start:.1f}s; maximum child RSS so far {peak:.0f} MiB')

    import filecmp
    for filename in ('champion_model.joblib', 'model_config.json'):
        if not filecmp.cmp('artifacts/model/' + filename, 'deploy/artifacts/' + filename, shallow=False):
            raise ValueError('Deployment differs from model bundle: ' + filename)
    for split in ('valid', 'test'):
        for folder, suffix in [('data_ready', ''), ('artifacts/module5', '_predictions')]:
            stem = split + suffix
            if not filecmp.cmp(f'{folder}/{stem}.parquet', f'deploy/data/{stem}_sample.parquet', shallow=False):
                raise ValueError('Deployment differs from saved split: ' + stem)
    run('module5/verify_bundle.py')
    run('module5/run_notebooks.py', '5')
    run('module5/report_figures.py', '--out', 'working/figures')
    run('-m', 'pytest', '-q', 'tests', demo=True)
    run('-m', 'monitoring.run', '--source', 'real', '--window', '24', '--delay', '1', demo=True)
    if not (rebuild or train):
        run('module5/refit_champion.py')
        return 'Frozen bundle, refit, notebook, API and monitoring passed.'

    with raw.open('rb') as stream:
        print('PaySim SHA256:', hashlib.file_digest(stream, 'sha256').hexdigest())
    run('module5/generate_synthetic.py', str(raw))
    if Path('/reference.csv.gz').is_file():
        run('-c', '''import pandas as pd
left, right = [pd.read_csv(p, chunksize=100000) for p in ('/reference.csv.gz','working/data_synthetic.csv.gz')]
diff = None
for a,b in zip(left,right,strict=True):
    assert set(a) == set(b) and a.index.equals(b.index)
    counts = a.ne(b[a.columns]).sum()
    diff = counts if diff is None else diff + counts
print('Differences vs supplied reference:', diff.to_dict())
assert not diff.any(), 'Generated data does not match the supplied reference'
''')
    run('module5/run_notebooks.py', '2', '3', '4')
    run('module5/prepare_modelling_data.py', '--output', 'working/rebuilt')
    run('-c', '''import pandas as pd
from pathlib import Path
import shutil
for name in ('train_undersampled', 'valid', 'test'):
    x = pd.read_parquet(f'working/rebuilt/{name}.parquet')
    y = pd.read_parquet(f'data_ready/{name}.parquet')
    print(name, 'differences:', x.ne(y).sum().to_dict())
    pd.testing.assert_frame_equal(x, y, check_exact=True, check_dtype=False)
for p in Path('working/rebuilt').iterdir():
    shutil.copyfile(p, Path('data_ready') / p.name)
''')
    run('module5/verify_bundle.py')
    run('module5/refit_champion.py')
    if train:
        run('module5/01_benchmark_matrix.py')
        run('module5/01_benchmark_matrix.py', '--weight-sweep')
        run('module5/02_tune_calibrate_cost_test.py')
        run('module5/verify_bundle.py')
        run('-c', '''import json
import numpy as np
import pandas as pd
from pathlib import Path
frozen = json.loads(Path('deploy/artifacts/model_config.json').read_text())
trained = json.loads(Path('artifacts/model/model_config.json').read_text())
for key in ('champion_name', 'features', 'calibrator', 'policy'):
    assert frozen[key] == trained[key], f'Trained {key} changed'
for split in ('valid', 'test'):
    a = pd.read_parquet(f'artifacts/module5/{split}_predictions.parquet')
    b = pd.read_parquet(f'deploy/data/{split}_predictions_sample.parquet')
    np.testing.assert_allclose(a.cal_prob, b.cal_prob, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(a.tier, b.tier)
    print(split, 'retrained scores matched the deployment; zero tier mismatches')
''')
        run('module5/03_generate_charts.py')
        run('module5/report_figures.py', '--out', 'working/figures')
        run('module5/run_notebooks.py', '5')
    return 'Raw rebuild and replay passed.' + (' Training and charts passed.' if train else '')
