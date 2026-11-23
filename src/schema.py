from __future__ import annotations

from pathlib import Path
import pandas as pd


PHASE_COLS: dict[str, str] = {
    "P1": "P1_Check_Result",
    "P2": "P2_Check_Result",
    "P3": "P3_Check_Result",
}

CTRL_COLS: dict[str, str] = {
    "P1": "Control_Type_P1",
    "P2": "Control_Type_P2",
    "P3": "Control_Type_P3",
}

FEATURE_COLS: list[str] = [
    "Shift",
    "Operator_Experience_Months",
    "Hours_Into_Shift",
    "Hours_Since_Maintenance",
    "Crimp_Machine_Lifetime_Hours",
    "Length_Tolerance_Pct",
    "Crimping_Mode",
    "Station_P1_ID",
    "Station_Sub_ID",
    "Wait_P1_P2_min",
    "Wait_P2_P3_min",
]

ID_COL = "Product_ID"
FINAL_TEST_COL = "Electrical_Test_Fail"


def load_observed_dataset(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Fichier observé introuvable : {data_path}")
    return pd.read_csv(data_path)


def available_features(df: pd.DataFrame) -> list[str]:
    return [c for c in FEATURE_COLS if c in df.columns]


def is_nok_result(series: pd.Series) -> pd.Series:
    """Identifie les statuts NOK_Rework et NOK_Scrap."""
    s = series.fillna("").astype(str).str.strip()
    return s.str.startswith("NOK")


def is_scrap_result(series: pd.Series) -> pd.Series:
    """Identifie les pièces rebutées en ligne."""
    s = series.fillna("").astype(str).str.strip()
    return s == "NOK_Scrap"