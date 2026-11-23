from __future__ import annotations

import json
from pathlib import Path

from markov_observed import build_markov_observed
from metrics_observed import compute_barrier_leakage, compute_observed_kpis
from modeling import fit_and_rank_factors
from schema import FINAL_TEST_COL, available_features, load_observed_dataset


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "harness_observed.csv"
    out_dir = root / "artifacts" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_obs = load_observed_dataset(data_path)
    feature_cols = available_features(df_obs)

    tested_mask = df_obs[FINAL_TEST_COL].notna()
    df_tested = df_obs.loc[tested_mask].copy()
    y_tested = df_tested[FINAL_TEST_COL].astype(int)

    kpis = compute_observed_kpis(df_obs)
    barriers_df = compute_barrier_leakage(df_obs)
    transitions_df, flows_df = build_markov_observed(df_obs)
    factors_df = fit_and_rank_factors(df_tested, y_tested, feature_cols)

    kpis["apparent_leak_rate_mean"] = (
        float(barriers_df["apparent_leak_rate"].mean()) if not barriers_df.empty else float("nan")
    )
    kpis["active_model"] = "random_forest"

    barriers_df.to_csv(out_dir / "barrier_leakage.csv", index=False)
    transitions_df.to_csv(out_dir / "markov_transitions.csv", index=False)
    flows_df.to_csv(out_dir / "propagation_flows.csv", index=False)
    factors_df.to_csv(out_dir / "factors_importance.csv", index=False)

    with open(out_dir / "kpis.json", "w", encoding="utf-8") as f:
        json.dump(kpis, f, indent=2, ensure_ascii=False)

    print(f"Pipeline terminé (random_forest). Tables enregistrées dans : {out_dir}")


if __name__ == "__main__":
    main()