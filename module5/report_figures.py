"""Build Section 6's weight comparison and threshold figures from saved experiments."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from verify_bundle import ART, ROOT, test_pair

BLUE, GREEN, AMBER, RED = '#2453a6', '#007860', '#c26700', '#bd3339'


def weight_comparison(out):
    families = ['XGB', 'LGBM', 'RF', 'LR']
    weights = [50, 100, 200, 400, 800, 1000]
    bench = pd.read_csv(ART / 'benchmark_results.csv').set_index('exp_id').pr_auc
    raw = pd.read_csv(ART / 'weight_sweep.csv')
    grid = raw.pivot(index='family', columns='weight', values='pr_auc').loc[families, weights]
    if len(raw) != grid.size or grid.isna().any().any():
        raise ValueError('Expected a complete four-family, six-weight grid')
    strategies = pd.DataFrame({
        '10:1': [bench[f'{key}_under10_C15'] for key in families],
        'Best weight': grid.max(axis=1),
        'SMOTENC': [bench[f'{key}_smotenc_C15'] for key in families],
    }, index=families)
    print(grid.assign(best_weight=grid.idxmax(axis=1)).to_string())
    print(strategies.to_string())
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 2.55), width_ratios=[1.6, 1], layout='constrained')
    for ax, data, title in zip(axes, [grid, strategies],
                               ['(a) Full training split: positive weight', '(b) Best AP by strategy']):
        winners = data.eq(data.max(axis=1), axis=0).to_numpy()
        ax.imshow(winners, cmap=matplotlib.colors.ListedColormap(['#edf3fa', GREEN]), aspect='auto')
        for (i, j), value in np.ndenumerate(data.to_numpy()):
            ax.text(j, i, f'{value:.4f}', ha='center', va='center', fontsize=10.5,
                    color='white' if winners[i, j] else '#11284e', weight='bold' if winners[i, j] else 'normal')
        ax.set_xticks(range(len(data.columns)), data.columns, fontsize=10)
        ax.set_yticks(range(4), families, fontsize=10)
        ax.set_xticks(np.arange(.5, len(data.columns)), minor=True)
        ax.set_yticks(np.arange(.5, len(families)), minor=True)
        ax.grid(which='minor', color='white', linewidth=2)
        ax.tick_params(axis='both', which='both', length=0)
        ax.xaxis.tick_top()
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=12, weight='bold', pad=9)
    fig.savefig(out / 'm6_fig1_weight_sweep_and_benchmark.png', dpi=240)
    plt.close(fig)


def costs(out):
    s = json.loads((ART / 'module5_summary.json').read_text(encoding='utf-8'))
    sweep = pd.DataFrame(s['binary_sweep_valid'])
    best = s['binary_best_valid']['0.05']['guarded']
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 3.9), layout='constrained')
    left.axvspan(0, sweep.loc[sweep.within_151_guardrail, 'threshold'].min(), color='#fce7e7')
    for alpha, line, color in [(2, '--', GREEN), (5, '-', BLUE), (10, ':', AMBER)]:
        left.plot(sweep.threshold, sweep[f'cost_alpha_{alpha}'] / 1e6, line, color=color,
                  label=f'{alpha}%', linewidth=2)
    left.axhline(s['tier3_valid']['total_business_cost'] / 1e6, color=GREEN, linewidth=1.5)
    left.text(.67, 105, 'Review + block (5%)', color=GREEN, ha='right', fontsize=10)
    left.text(.015, 475, 'Above 1.51%\nfalse-block limit', color=RED, fontsize=10)
    left.scatter(best['threshold'], best['total_business_cost'] / 1e6, color=BLUE, zorder=3)
    left.annotate('Binary optimum', (best['threshold'], best['total_business_cost'] / 1e6),
                  xytext=(.34, 170), arrowprops={'arrowstyle': '->', 'color': BLUE}, color=BLUE, fontsize=10)
    left.set(xlim=(0, .7), ylim=(0, 810), xlabel='Binary threshold', ylabel='Loss (million CU)')
    left.legend(loc='upper left', ncol=3, fontsize=10, title='False-block cost as % of value', frameon=False)
    left.set_title('(a) Validation loss', weight='bold')
    # Only the 0.50 baseline needs replay; the other five policies are in the summary.
    _, pred = test_pair()
    fraud = pred.isFraud == 1
    flagged = pred.cal_prob >= .5
    default = {'fraud_missed_value': pred.amount[fraud & ~flagged].sum(),
               'fp_friction_cost': .05 * pred.amount[~fraud & flagged].sum()}
    eda = s['eda_baselines_test']
    rows = [eda['Do Nothing (Approve All)'], eda['Documented Rule (TRANSFER > 200k)'],
            next(v for k, v in eda.items() if k.startswith('Amount-Only')), default, s['test_binary_frozen']]
    tier = s['test_tier3_frozen']['cost_breakdown']
    parts = np.array([[r['fraud_missed_value'], r['fp_friction_cost'], 0, 0] for r in rows] +
                     [[tier['missed_fraud_approved'], tier['autoblock_false_decline'],
                       tier['review_fraud_slip'], tier['review_ops_and_friction']]]) / 1e6
    labels = ['Approve all', 'Transfer rule', 'Amount rule', 'Default 0.50', 'Binary 0.30', 'Three tiers']
    for i, (color, label) in enumerate(zip([RED, AMBER, BLUE, GREEN],
                                           ['Approved fraud', 'False blocks', 'Review misses', 'Review cost'])):
        right.barh(labels, parts[:, i], left=parts[:, :i].sum(axis=1), color=color, label=label, height=.64)
    for i, total in enumerate(parts.sum(axis=1)):
        right.text(total + 28, i, f'{total:,.1f}', va='center', fontsize=10)
    right.invert_yaxis()
    right.set(xlim=(0, 2770), xlabel='Loss (million CU)')
    right.set_title('(b) Frozen test policies', weight='bold')
    right.legend(loc='lower right', frameon=False, fontsize=10)
    for ax in (left, right):
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out / 'm6_fig3_cost_and_thresholds.png', dpi=240)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'docs/figs')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    weight_comparison(args.out)
    costs(args.out)
