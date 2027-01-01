"""Reconstruct the team's categorical PaySim extension (docs/synthetic_data.md)."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Field -> entity, labels in sampling order, base probabilities, label shifts,
# balance-inconsistency shifts. Sampling order differs from ordinal risk order.
SPEC = {
    'account_age': ('nameOrig', ['<30d', '30-180d', '180-365d', '>1y'],
                    [.05, .15, .20, .60], [1, .4, 0, -.2], [.3, .1, 0, 0]),
    'device_status': ('nameOrig', ['known', 'new', 'suspicious'],
                      [.85, .13, .02], [0, .8, 1.5], [0, .4, .8]),
    'failed_attempts': ('nameOrig', ['0', '1', '2-3', '4+'],
                        [.90, .07, .025, .005], [0, .6, 1.2, 1.8], [0, .2, .4, .6]),
    'addr_mismatch': ('nameDest', ['match', 'mismatch'], [.93, .07], [0, 1], [0, .3]),
    'ip_billing_dist': ('nameDest', ['same_city', 'same_country', 'foreign_near', 'foreign_far'],
                        [.80, .15, .04, .01], [0, .5, 1, 1.5], [0, .2, .4, .6]),
}
BASE = ['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'newbalanceOrig',
        'nameDest', 'oldbalanceDest', 'newbalanceDest', 'isFraud', 'isFlaggedFraud']


def generate(frame, seed=42, sigma=.5, fraud_scale=1., inc_scale=.25):
    if list(frame) != BASE or frame.isna().any().any():
        raise ValueError('Expected the eleven original PaySim columns, in order, with no missing values')
    df = frame.sort_values('step', kind='stable', ignore_index=True)
    rng = np.random.default_rng(seed)
    df['consistent'] = np.isclose(abs(df.oldbalanceOrg - df.newbalanceOrig), df.amount,
                                  rtol=1e-5, atol=1e-8).astype('int8')
    fraud = df.isFraud.to_numpy(dtype='float32')[:, None] * np.float32(fraud_scale)
    inc = (1 - df.consistent.to_numpy(dtype='float32')[:, None]) * np.float32(inc_scale)
    last_entity = None
    for col, (entity, labels, base, w_fraud, w_inc) in SPEC.items():
        if entity != last_entity:
            ids, unique = pd.factorize(df[entity], sort=False)
            count = len(unique)
            del unique
            last_entity = entity
        # Preserve the draw order: all per-entity normals, then one uniform per row.
        effects = rng.standard_normal((count, len(labels)), dtype=np.float32) * np.float32(sigma)
        uniforms = rng.random(len(df), dtype=np.float32)
        codes = np.empty(len(df), dtype='int8')
        chosen = np.empty(len(df), dtype='float32')
        for start in range(0, len(df), 250_000):
            sl = slice(start, start + 250_000)
            logits = (np.log(np.asarray(base, dtype='float32'))
                      + fraud[sl] * np.asarray(w_fraud, dtype='float32')
                      + inc[sl] * np.asarray(w_inc, dtype='float32') + effects[ids[sl]])
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            p = weights / weights.sum(axis=1, keepdims=True)
            codes[sl] = (uniforms[sl, None] > p.cumsum(axis=1)[:, :-1]).sum(axis=1)
            chosen[sl] = p[np.arange(len(p)), codes[sl]]
        df[col] = pd.Categorical.from_codes(codes, categories=labels)
        df[col + '_p'] = chosen.round(4)
        del effects
    df['hour_of_day'] = ((df.step - 1) % 24).astype('int8')
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--output', type=Path, default=Path('working/data_synthetic.csv.gz'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fraud-scale', type=float, default=1.)
    parser.add_argument('--inc-scale', type=float, default=.25)
    args = parser.parse_args()
    params = dict(seed=args.seed, sigma=.5, fraud_scale=args.fraud_scale, inc_scale=args.inc_scale)
    if args.raw.resolve() == args.output.resolve() or not args.output.name.endswith('.csv.gz'):
        parser.error('Use a separate .csv.gz output file')
    df = generate(pd.read_csv(args.raw), **params)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename=str(args.output), mode='wb', compresslevel=1, mtime=0) as stream:
        df.to_csv(stream, index=False, lineterminator='\n')
    args.output.with_name('data_synthetic_meta.json').write_text(
        json.dumps(dict(**params, spec=SPEC, rows=len(df)), indent=2) + '\n', encoding='utf-8')
    print(f'Generated {len(df):,} rows in {args.output}')


if __name__ == '__main__':
    main()
