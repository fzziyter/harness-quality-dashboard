from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def fit_and_rank_factors(
    df_tested: pd.DataFrame,
    target: pd.Series,
    feature_cols: list[str],
) -> pd.DataFrame:
    if not feature_cols or len(df_tested) < 20:
        return pd.DataFrame(columns=["model", "feature", "importance", "importance_share"])

    X = df_tested[feature_cols].copy()
    y = target.astype(int).values

    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    pipe = Pipeline([("prep", preprocessor), ("rf", rf)])
    pipe.fit(X, y)

    encoded_names: list[str] = []
    if num_cols:
        encoded_names.extend(num_cols)
    if cat_cols:
        ohe = pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
        encoded_names.extend(list(ohe.get_feature_names_out(cat_cols)))

    raw_imp = pipe.named_steps["rf"].feature_importances_
    imp_df = pd.DataFrame({"raw_feature": encoded_names, "importance": raw_imp})

    def parent_col(col_name: str) -> str:
        for base in feature_cols:
            if col_name == base or col_name.startswith(f"{base}_"):
                return base
        return col_name

    imp_df["feature"] = imp_df["raw_feature"].apply(parent_col)
    agg = (
        imp_df.groupby("feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    total = agg["importance"].sum()
    agg["importance_share"] = agg["importance"] / total if total > 0 else 0.0
    agg["model"] = "random_forest"
    return agg[["model", "feature", "importance", "importance_share"]]