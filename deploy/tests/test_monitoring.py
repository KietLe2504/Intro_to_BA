import numpy as np, pandas as pd, pytest
from monitoring import core, scenarios, evidently_report

@pytest.fixture(scope="module")
def stream():
    return core.load_synthetic(seed=7)

def run(stream, scen, start=20, window=4, delay=1):
    ref, cur = stream
    cur = scenarios.apply(cur, scen, start)
    return core.evaluate(ref, cur, window, delay, int(cur.step.max())), cur

def test_psi_basics():
    rng = np.random.default_rng(0); a = rng.normal(size=5000)
    assert core.psi(a, rng.normal(size=5000), False) < 0.05
    assert core.psi(a, rng.normal(1.0, 1, 5000), False) > 0.25
    assert core.psi([0] * 90 + [1] * 10, [0] * 50 + [1] * 50, True) > 0.25

def test_vectorised_features_match_engine():
    from app.engine import get_engine
    from app.synth import generate
    raw = generate(60, 0, 3, seed=3); e = get_engine()
    vec = core.featurize_frame(raw)
    for i in range(0, len(raw), 17):
        row = e.featurize(raw.iloc[i].to_dict())
        assert np.allclose([row[f] for f in core.FEATURES], vec.iloc[i].to_numpy(dtype=float))

def test_no_false_alarm_without_drift(stream):
    ev, _ = run(stream, None)
    assert core.current_status(ev)["worst"] == 0 and (ev.worst == 0).all()

def test_inflation_is_caught_by_drift_and_fpr(stream):
    ev, _ = run(stream, "inflation")
    assert ev.s_drift.max() >= 1 and ev.s_fpr.max() == 2
    assert "RE-THRESHOLD" in " ".join(ev.action)
    assert core.current_status(ev)["worst"] == 2

def test_evasion_is_invisible_to_drift_but_caught_by_performance(stream):
    ev, _ = run(stream, "evasion")
    assert ev.drift_share.max() < 0.1            # inputs look normal ...
    assert ev.s_vdr.max() == 2                   # ... but detection collapses
    assert "RETRAIN" in " ".join(ev.action)

def test_label_delay_hides_performance_signal(stream):
    ref, cur = stream; cur = scenarios.apply(cur, "evasion", 20)
    ev = core.evaluate(ref, cur, 4, delay=40, now_step=int(cur.step.max()))   # labels never arrive
    assert ev.s_vdr.max() == 0 and not ev.labeled.any()

def test_thin_windows_are_skipped():
    ref, cur = core.load_synthetic(per_step=10)       # 10 rows per step -> windows of 4 steps are too thin
    ev = core.evaluate(ref, cur, 4, 1, int(cur.step.max()))
    assert ev.thin.all() and (ev.worst == 0).all()

def test_suggested_threshold_respects_guardrail(stream):
    _, cur = run(stream, "inflation")
    late = cur[cur.step >= 20]
    sg = core.suggest_t_block(late)
    assert sg["fpr_value"] <= core.TRG["fpr_guardrail"] and sg["t_block"] > core.POL["t_block"]

def test_evidently_report(stream, tmp_path):
    pytest.importorskip("evidently")
    ref, cur = stream
    res = evidently_report.build(ref, cur.head(3000), tmp_path / "r.html")
    assert (tmp_path / "r.html").stat().st_size > 10_000 and 0 <= res["drift_share"] <= 1


def test_frozen_paysim_replay():
    # Both full split pairs are required, including valid_predictions_sample.parquet.
    ref, cur = core.load("valid"), core.load("test")
    assert (len(ref), len(cur)) == (208896, 89688)
    assert ref.step.max() == 624 and cur.step.min() == 625
    ev = core.evaluate(ref, cur, 24, 1, int(cur.step.max()))
    assert ev.n.tolist() == [8578, 14661, 54890, 11287, 272]
    assert not ev.thin.any()
    assert ev.labeled.tolist() == [True, True, True, True, False]
    assert ev.s_fpr.tolist() == [0, 1, 2, 0, 0]
    assert "RE-THRESHOLD" in ev.iloc[2].action
    last = ev.iloc[-1]
    assert last.s_drift == 2 and np.isnan(last.eff_vdr) and np.isnan(last.fpr_value)
    assert core.current_status(ev)["label"] == last.label
