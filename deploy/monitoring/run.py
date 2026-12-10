"""CLI: python -m monitoring.run --source synthetic --scenario inflation --start 20 --window 4 --delay 1"""
import argparse, json
from pathlib import Path
import pandas as pd
from . import core, scenarios, evidently_report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--scenario", choices=["none", "inflation", "evasion"], default="none")
    ap.add_argument("--start", type=int, default=20, help="step where the injected drift begins")
    ap.add_argument("--window", type=int, default=4, help="steps per monitoring window")
    ap.add_argument("--delay", type=int, default=1, help="steps until fraud labels are known")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    ref, cur = core.load_synthetic() if a.source == "synthetic" else (core.load("valid"), core.load("test"))
    cur = scenarios.apply(cur, None if a.scenario == "none" else a.scenario, a.start)
    now = int(cur.step.max())
    ev = core.evaluate(ref, cur, a.window, a.delay, now)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / "monitoring_windows.csv", index=False)
    rep = evidently_report.build(ref, cur, out / "drift_report.html")
    cs = core.current_status(ev)
    summary = {"source": a.source, "scenario": a.scenario, "window_steps": a.window, "label_delay": a.delay,
               "windows": int(len(ev)), "decided_on_window": cs["label"], "status": core.SEVERITY[cs["worst"]], "action": cs["action"],
               "any_action_required": bool((ev["worst"] == 2).any()), "evidently": rep}
    (out / "monitoring_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    show = [c for c in ["label", "n", "drift_share", "score_psi", "eff_vdr", "fpr_value", "calib_ratio", "worst", "action"] if c in ev]
    print(ev[show].round(3).to_string(index=False)); print(json.dumps(summary, indent=2, default=str))

if __name__ == "__main__":
    main()
