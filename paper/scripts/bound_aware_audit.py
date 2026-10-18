"""Re-score the published four-hour run with the counterfactual limited to feasible directions.

The fold models are replayed on the saved bars so each direction is scored on its own. A
direction is waived only when the position limit puts it out of reach; ablation, sensitivity
and any other required direction still count. A bar is untestable only when nothing is left.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from crta.agent import batch_observation
from crta.data import FEATURE_COLS
from crta.regime import REGIMES
from crta.verify import audit_many

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "paper" / "results" / "run"
BARS = RUN / "bars.parquet"
OUT = ROOT / "paper" / "results" / "bound_aware_4h.json"


def main() -> None:
    bars = pd.read_parquet(BARS)
    feats = bars[list(FEATURE_COLS)].to_numpy(dtype=float)
    probs = bars[list(REGIMES)].to_numpy(dtype=float)
    before = bars["position_before"].to_numpy(dtype=float)
    fold = bars["fold"].to_numpy()
    models = {k: PPO.load(RUN / f"fold{k}_conditioned.zip", device="cpu") for k in np.unique(fold)}
    n = len(bars)

    def predict(batch):
        idx = np.arange(len(batch)) % n
        obs = batch_observation(feats[idx], batch, before[idx], True)
        out = np.empty(len(batch))
        for k, model in models.items():
            rows = fold[idx] == k
            action, _ = model.predict(obs[rows], deterministic=True)
            out[rows] = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        return out

    res = audit_many(predict, probs, bound_aware=True)
    # The re-score means nothing unless the replay reproduces the run's own verdicts.
    for key in ("pass_ablation", "pass_cf", "pass_sens", "passed"):
        if not np.array_equal(res[key], bars[key].to_numpy(dtype=bool)):
            raise SystemExit(f"replay does not reproduce {key} of {BARS}")
    testable = ~res["cf_untestable"]
    out = {
        "n_bars": int(n),
        "n_passed": int(res["passed"].sum()),
        "faith_rate": float(res["passed"].mean()),
        "n_untestable": int(res["cf_untestable"].sum()),
        "untestable_share": float(res["cf_untestable"].mean()),
        "n_testable": res["n_testable"],
        "n_passed_testable": int(res["passed_bound_aware"].sum()),
        "faith_rate_testable": res["faith_rate_testable"],
        "cf_rate_testable": float(res["pass_cf_bound_aware"][testable].mean()),
        "share_abs_action_gt_095": float(np.mean(np.abs(res["action"]) > 0.95)),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
