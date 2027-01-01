"""Replay the release on CPU, optionally rebuilding from PaySim in an isolated directory."""
import argparse
import filecmp
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DEPLOY = ROOT / 'deploy'
SPLITS = ('train_undersampled', 'valid', 'test')


def run(root, *args, demo=False):
    # The API and analysis have different NumPy and pandas pins.
    command = [sys.executable]
    if demo:
        command = ['uv', 'run', '--no-project', '--isolated', '--python', '3.13',
                   '--with-requirements', 'requirements.txt', '--with-requirements',
                   'requirements-dev.txt', 'python']
    print('+', *command, *args, flush=True)
    subprocess.run([*command, *args], cwd=root, check=True)


def check_release():
    pairs = [(ROOT / 'artifacts/model' / name, DEPLOY / 'artifacts' / name)
             for name in ('champion_model.joblib', 'model_config.json')]
    for split in ('valid', 'test'):
        for folder, suffix in [('data_ready', ''), ('artifacts/module5', '_predictions')]:
            stem = split + suffix
            pairs.append((ROOT / folder / f'{stem}.parquet', DEPLOY / 'data' / f'{stem}_sample.parquet'))
    for original, deployed in pairs:
        if not filecmp.cmp(original, deployed, shallow=False):
            raise ValueError(f'Deployment differs from release: {deployed}')
    run(ROOT, 'module5/verify_bundle.py')
    run(ROOT, 'module5/run_notebooks.py', '5')
    run(ROOT, 'module5/report_figures.py', '--out', 'working/figures')
    run(ROOT, 'module5/refit_champion.py')
    run(DEPLOY, '-m', 'pytest', '-q', 'tests', demo=True)
    run(DEPLOY, '-m', 'monitoring.run', '--source', 'real', '--window', '24', '--delay', '1', demo=True)


def compare_archive(reference, generated):
    import pandas as pd
    with pd.read_csv(reference, chunksize=100_000) as left, pd.read_csv(generated, chunksize=100_000) as right:
        for a, b in zip(left, right, strict=True):
            pd.testing.assert_frame_equal(a, b, check_like=True, check_exact=True, check_dtype=False)
    print('Synthetic columns matched the supplied archive.', flush=True)


def rebuild(raw, reference):
    import pandas as pd
    with raw.open('rb') as stream:
        print('PaySim SHA256:', hashlib.file_digest(stream, 'sha256').hexdigest())
    # Training scripts use paths relative to their source. Run copies so training
    # cannot overwrite the release, and never copy a pre-existing training split.
    root = Path(tempfile.mkdtemp(prefix='rebuild-', dir=ROOT / 'working'))
    print('Rebuild directory:', root, flush=True)
    for pattern in ('module/*.ipynb', 'module5/*.py', 'artifacts/model/*', 'artifacts/module5/*.json',
                    'artifacts/module5/*.parquet', 'artifacts/module5/*.csv'):
        for src in ROOT.glob(pattern):
            dst = root / src.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    os.environ['PAYSIM_RAW'] = str(raw)
    generated = root / 'working/data_synthetic.csv.gz'
    os.environ['PAYSIM_SYNTHETIC'] = str(generated)
    run(root, 'module5/generate_synthetic.py', str(raw))
    if reference:
        compare_archive(reference, generated)
    run(root, 'module5/run_notebooks.py', '2', '3', '4')
    run(root, 'module5/prepare_modelling_data.py')
    for split in SPLITS:
        path = Path('data_ready') / f'{split}.parquet'
        pd.testing.assert_frame_equal(pd.read_parquet(root / path), pd.read_parquet(ROOT / path),
                                      check_exact=True, check_dtype=False)
        print(f'{split}: rebuilt values and row order match the release.', flush=True)
    run(root, 'module5/verify_bundle.py')
    run(root, 'module5/refit_champion.py')
    return root


def train(root):
    import numpy as np
    import pandas as pd
    run(root, 'module5/01_benchmark_matrix.py')
    run(root, 'module5/01_benchmark_matrix.py', '--weight-sweep')
    run(root, 'module5/02_tune_calibrate_cost_test.py')
    run(root, 'module5/verify_bundle.py')
    frozen = json.loads((DEPLOY / 'artifacts/model_config.json').read_text(encoding='utf-8'))
    trained = json.loads((root / 'artifacts/model/model_config.json').read_text(encoding='utf-8'))
    for key in ('champion_name', 'features', 'calibrator', 'policy'):
        if frozen[key] != trained[key]:
            raise ValueError(f'Trained {key} differs from deployment')
    for split in ('valid', 'test'):
        a = pd.read_parquet(root / f'artifacts/module5/{split}_predictions.parquet')
        b = pd.read_parquet(DEPLOY / f'data/{split}_predictions_sample.parquet')
        np.testing.assert_allclose(a.cal_prob, b.cal_prob, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(a.tier, b.tier)
        print(split, 'retrained scores matched deployment; zero tier mismatches')
    run(root, 'module5/03_generate_charts.py')
    run(root, 'module5/report_figures.py', '--out', 'working/figures')
    run(root, 'module5/run_notebooks.py', '5')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', type=Path, metavar='CSV', help='Original 11-column PaySim CSV')
    parser.add_argument('--reference', type=Path, help='Optional synthetic archive to compare after generation')
    parser.add_argument('--train', action='store_true', help='Also rerun the full search after --rebuild')
    args = parser.parse_args()
    if (args.train or args.reference) and not args.rebuild:
        parser.error('--train and --reference require --rebuild CSV')
    for path in (args.rebuild, args.reference):
        if path and not path.is_file():
            parser.error(f'Input not found: {path}')
    os.environ.update(MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='4',
                      PYTHONUNBUFFERED='1', SCORE_LOG=os.devnull)
    (ROOT / 'working').mkdir(exist_ok=True)
    check_release()
    if args.rebuild:
        root = rebuild(args.rebuild.resolve(), args.reference)
        if args.train:
            train(root)
    print('All requested checks passed.')


if __name__ == '__main__':
    main()
