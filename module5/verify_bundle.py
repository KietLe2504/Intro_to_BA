"""Replay the saved Module 5 test bundle without training or selecting thresholds."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts' / 'module5'
MODEL = ROOT / 'artifacts' / 'model'


def test_pair(root=ROOT):
    # Use a matched pair, never mix a regenerated split with a deployment sample.
    deploy = root / 'deploy' / 'data'
    for features, predictions in [
        (root / 'data_ready/test.parquet', root / 'artifacts/module5/test_predictions.parquet'),
        (deploy / 'test_sample.parquet', deploy / 'test_predictions_sample.parquet'),
    ]:
        if features.is_file() and predictions.is_file():
            x, saved = pd.read_parquet(features), pd.read_parquet(predictions)
            for key in ('step', 'type', 'amount', 'isFraud'):
                np.testing.assert_array_equal(x[key].to_numpy(), saved[key].to_numpy(), err_msg=key)
            return x, saved
    raise FileNotFoundError('No complete test pair. See docs/MODULE_5_MODEL_REPORT.md.')


def policy_table(y, scores, policy):
    rows = []
    for name, threshold in [
        ('Default', 0.5), ('Binary', policy['t_binary_guarded']),
        ('Auto-block only', policy['t_block']), ('Review or block', policy['t_review']),
    ]:
        alerts = scores >= threshold
        prec, rec, f1, _ = precision_recall_fscore_support(y, alerts, average='binary', zero_division=0)
        rows.append([name, threshold, alerts.sum(), prec, rec, f1])
    return pd.DataFrame(rows, columns=['decision', 'threshold', 'alerts', 'precision', 'recall', 'F1'])


def verify():
    cfg = json.loads((MODEL / 'model_config.json').read_text(encoding='utf-8'))
    summary = json.loads((ART / 'module5_summary.json').read_text(encoding='utf-8'))
    meta = json.loads((ROOT / 'data_ready/metadata.json').read_text(encoding='utf-8'))
    x, saved = test_pair()
    if len(x) != meta['splits']['test']['rows'] or not x.step.between(625, 743).all():
        raise ValueError('Expected the complete frozen test split, not a stratified subset')
    if cfg['features'] != meta['features'] or cfg['champion_name'] != summary['champion_name']:
        raise ValueError('Model, features and results do not describe the same run')
    model = joblib.load(MODEL / cfg['model_file'])
    raw = model.predict_proba(x[cfg['features']].to_numpy(dtype=np.float32))[:, 1].astype(float)
    np.testing.assert_allclose(raw, saved.raw_prob, atol=1e-6, rtol=0)
    c, policy = cfg['calibrator_params'], cfg['policy']
    raw = np.clip(raw, 1e-6, 1 - 1e-6)
    z = c['coef'] * np.log(raw / (1 - raw)) + c['intercept']
    p = 1 / (1 + np.exp(-z))
    np.testing.assert_allclose(p, saved.cal_prob, atol=1e-5, rtol=0)
    block = p >= policy['t_block']
    review = (p >= policy['t_review']) & ~block
    tiers = np.where(block, 'AUTO_BLOCK', np.where(review, 'MANUAL_REVIEW', 'APPROVE'))
    np.testing.assert_array_equal(tiers, saved.tier.to_numpy())

    y, a = x.isFraud.to_numpy(dtype=bool), x.amount.to_numpy(dtype=float)
    costs = policy['cost_assumptions']
    expected = cfg['test_metrics_frozen']
    result = expected['three_tier']
    if result != summary['test_tier3_frozen']:
        raise ValueError('Test summary differs from the exported configuration')
    loss = (costs['fn_cost_rate'] * a[y & ~(review | block)].sum()
            + costs['fp_autoblock_alpha'] * a[~y & block].sum()
            + costs['review_fixed_cost'] * review.sum()
            + costs['review_legit_friction'] * a[~y & review].sum()
            + (1 - costs['review_fraud_catch_rate']) * a[y & review].sum())
    stopped = a[y & block].sum() + costs['review_fraud_catch_rate'] * a[y & review].sum()
    fpr = a[~y & block].sum() / a[~y].sum()
    np.testing.assert_allclose([average_precision_score(y, p), roc_auc_score(y, p)],
                               [expected['pr_auc'], expected['roc_auc']], atol=5e-6, rtol=0)
    np.testing.assert_allclose(loss, result['total_business_cost'], atol=0.01, rtol=0)
    np.testing.assert_allclose(100 * stopped / a[y].sum(), result['effective_vdr_pct'], atol=.005, rtol=0)
    np.testing.assert_allclose(100 * fpr, result['fpr_value_autoblock_pct'], atol=.00005, rtol=0)
    load = pd.Series(review).groupby(x.step.to_numpy()).sum()
    print(f'{len(y):,} rows: max calibrated difference {np.max(abs(p - saved.cal_prob)):.2e}; zero tier mismatches')
    print(f'Cost {loss:,.2f} CU; effective VDR {stopped / a[y].sum():.2%}; false blocks by value {fpr:.2%}')
    print(f'Reviews/hour: mean {load.mean():.2f}, peak {load.max()}, '
          f'{(load > costs["review_max_per_step"]).sum()}/{len(load)} hours above the mean-load target')
    return policy_table(y, p, policy)


if __name__ == '__main__':
    print(verify().to_string(index=False))
