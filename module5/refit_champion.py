"""Refit the selected XGBoost + Platt model, without retuning or rewriting artifacts."""
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data_ready'
RESULTS = ROOT / 'artifacts' / 'module5'


def compare(split, frame, raw, calibrated, policy):
    saved = pd.read_parquet(RESULTS / f'{split}_predictions.parquet')
    for key in ('step', 'type', 'amount', 'isFraud'):
        np.testing.assert_array_equal(frame[key].to_numpy(), saved[key].to_numpy(), err_msg=key)
    np.testing.assert_allclose(raw, saved.raw_prob, rtol=0, atol=1e-6)
    np.testing.assert_allclose(calibrated, saved.cal_prob, rtol=0, atol=1e-5)
    tiers = np.where(calibrated >= policy['t_block'], 'AUTO_BLOCK',
                     np.where(calibrated >= policy['t_review'], 'MANUAL_REVIEW', 'APPROVE'))
    np.testing.assert_array_equal(tiers, saved.tier.to_numpy())
    print(f'{split}: {len(saved):,} scores matched, zero tier mismatches')


def main():
    stage2 = import_module('02_tune_calibrate_cost_test')
    config = json.loads((ROOT / 'artifacts/model/model_config.json').read_text(encoding='utf-8'))
    if config['champion_name'] != 'XGBoost_Tuned_under10' or config['calibrator'] != 'Platt_Sigmoid_OOF':
        raise ValueError('This check is specific to the released XGBoost + Platt pipeline')
    features = config['features']
    train = pd.read_parquet(DATA / 'train_undersampled.parquet')
    valid = pd.read_parquet(DATA / 'valid.parquet')
    model = XGBClassifier(**config['hyperparameters'], tree_method='hist', eval_metric='aucpr',
                          n_jobs=4, random_state=stage2.SEED)
    model.fit(train[features].to_numpy(dtype=np.float32), train.isFraud.to_numpy(dtype=np.int8))
    raw = model.predict_proba(valid[features].to_numpy(dtype=np.float32))[:, 1]
    labels = valid.isFraud.to_numpy(dtype=np.int8)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=stage2.SEED)
    oof = np.empty(len(valid), dtype=np.float64)
    for fit, held in folds.split(raw, labels):
        oof[held] = stage2.PlattCalibrator().fit(raw[fit], labels[fit]).predict(raw[held])
    final = stage2.PlattCalibrator().fit(raw, labels)
    policy = config['policy']
    compare('valid', valid, raw, oof, policy)
    optimum = stage2.optimize_three_tier_thresholds(oof, labels, valid.amount.to_numpy(), valid.step.nunique())
    for key in ('t_review', 't_block'):
        if optimum[key] != policy[key]:
            raise ValueError(f'Validation {key}: {optimum[key]} differs from release {policy[key]}')
    print('Validation cutoffs:', optimum['t_review'], optimum['t_block'])
    test = pd.read_parquet(DATA / 'test.parquet')
    raw_test = model.predict_proba(test[features].to_numpy(dtype=np.float32))[:, 1]
    compare('test', test, raw_test, final.predict(raw_test), policy)


if __name__ == '__main__':
    main()
