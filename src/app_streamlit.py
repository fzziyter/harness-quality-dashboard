from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Pilotage Qualité — Ligne d'assemblage",
    layout="wide",
)


def _safe_float(value: object, default: float = 0.0) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    try:
        num = float(value)  # type: ignore[arg-type]
        return default if np.isnan(num) else num
    except (TypeError, ValueError):
        return default


def load_tables(tables_dir: Path) -> dict[str, object]:
    def read_csv_safe(name: str) -> pd.DataFrame:
        p = tables_dir / name
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    kpis_path = tables_dir / "kpis.json"
    kpis = (
        json.loads(kpis_path.read_text(encoding="utf-8")) if kpis_path.exists() else {}
    )

    return {
        "kpis": kpis,
        "factors": read_csv_safe("factors_importance.csv"),
        "barriers": read_csv_safe("barrier_leakage.csv"),
        "transitions": read_csv_safe("markov_transitions.csv"),
        "flows": read_csv_safe("propagation_flows.csv"),
    }


def render_kpis(kpis: dict[str, object]) -> None:
    final_rej = _safe_float(kpis.get("final_reject_rate_tested", 0.0), 0.0)
    p1_nok = _safe_float(kpis.get("p1_observed_nok_rate", np.nan), np.nan)
    p2_nok = _safe_float(kpis.get("p2_observed_nok_rate", np.nan), np.nan)
    p3_nok = _safe_float(kpis.get("p3_observed_nok_rate", np.nan), np.nan)
    leak_mean = _safe_float(kpis.get("apparent_leak_rate_mean", 0.0), 0.0)

    r1 = st.columns(2)
    r1[0].metric("Rebut test final [Observé]", f"{final_rej:.2%}")
    r1[1].metric("Fuite apparente moy.", f"{leak_mean:.2%}")

    r2 = st.columns(3)
    r2[0].metric(
        "Défauts P1 [Observé]",
        "N/A" if np.isnan(p1_nok) else f"{p1_nok:.2%}",
    )
    r2[1].metric(
        "Défauts P2 [Observé]",
        "N/A" if np.isnan(p2_nok) else f"{p2_nok:.2%}",
    )
    r2[2].metric(
        "Défauts P3 [Observé]",
        "N/A" if np.isnan(p3_nok) else f"{p3_nok:.2%}",
    )


def render_propagation_graph(flows: pd.DataFrame) -> None:
    st.subheader("Carte de propagation observée ")
    st.caption(
        "Épaisseur proportionnelle à la probabilité de transition NOK ; "
        "étiquettes : probabilité p | ratio d'amplification"
    )

    if flows.empty:
        st.info("Aucun flux de propagation disponible.")
        return

    node_positions = {
        "P1": (0.0, 1.0),
        "P2": (1.0, 1.0),
        "P3": (2.0, 1.0),
        "TEST_NOK": (3.0, 0.35),
    }

    node_labels = {
        "P1": "P1 Coupe / Sertissage",
        "P2": "P2 Sous-assemblage",
        "P3": "P3 Assemblage final",
        "TEST_NOK": "Test final (Rejet)",
    }

    fig = go.Figure()

    for idx, row in flows.reset_index(drop=True).iterrows():
        src = str(row["source"])
        dst = str(row["target"])

        if src not in node_positions or dst not in node_positions:
            continue

        x0, y0 = node_positions[src]
        x1, y1 = node_positions[dst]

        prop = _safe_float(row.get("propagation_prob", 0.0), 0.0)
        amp = _safe_float(row.get("amplification_ratio", np.nan), np.nan)

        amp_txt = "xN/A" if np.isnan(amp) else f"x{amp:.2f}"

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(
                    width=max(2.5, min(10.0, 2.5 + prop * 10.0)),
                    color="#0f766e",
                ),
                showlegend=False,
            )
        )

        fig.add_annotation(
            x=(x0 + x1) / 2.0,
            y=(y0 + y1) / 2.0,
            text=f"p={prop:.2f} | {amp_txt}",
            showarrow=False,
            yshift=20 if idx % 2 == 0 else -24,
            font=dict(size=11, color="#0f172a"),
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            borderpad=3,
        )

    fig.add_trace(
        go.Scatter(
            x=[node_positions[k][0] for k in node_positions],
            y=[node_positions[k][1] for k in node_positions],
            mode="markers+text",
            marker=dict(
                size=34,
                color=["#16325b", "#16325b", "#16325b", "#b91c1c"],
            ),
            text=[node_labels[k] for k in node_positions],
            textposition="bottom center",
            showlegend=False,
        )
    )

    fig.update_layout(
        height=310,
        margin=dict(l=20, r=20, t=20, b=45),
        xaxis=dict(visible=False, range=[-0.35, 3.35]),
        yaxis=dict(visible=False, range=[-0.15, 1.38]),
        plot_bgcolor="#f8fafc",
    )

    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = load_tables(root / "artifacts" / "tables")

    kpis: dict[str, object] = data["kpis"]  # type: ignore[assignment]
    factors: pd.DataFrame = data["factors"]  # type: ignore[assignment]
    barriers: pd.DataFrame = data["barriers"]  # type: ignore[assignment]
    transitions: pd.DataFrame = data["transitions"]  # type: ignore[assignment]
    flows: pd.DataFrame = data["flows"]  # type: ignore[assignment]

    with st.sidebar:
        st.header("Navigation")
        section = st.radio(
            "Vue active",
            options=[
                "Synthèse & Propagation ",
                "Facteurs & Barrières",
            ],
        )

    st.title("Pilotage Qualité — Ligne d'assemblage")
    st.caption(
        f"Données observées uniquement · Modèle actif : "
        f"{kpis.get('active_model', 'random_forest')}"
    )

    render_kpis(kpis)
    st.divider()

    if section == "Synthèse & Propagation ":
        render_propagation_graph(flows)

        st.subheader("Transitions observées ")
        st.dataframe(
            transitions,
            use_container_width=True,
            hide_index=True,
        )

    else:
        c_left, c_right = st.columns(2)

        with c_left:
            st.subheader("Importance des variables")

            if not factors.empty:
                fig_f = px.bar(
                    factors.sort_values("importance_share", ascending=True),
                    x="importance_share",
                    y="feature",
                    orientation="h",
                )
                st.plotly_chart(fig_f, use_container_width=True)

            st.dataframe(
                factors,
                use_container_width=True,
                hide_index=True,
            )

        with c_right:
            st.subheader("Fuite apparente par barrière")

            if not barriers.empty:
                fig_b = px.bar(
                    barriers,
                    x="apparent_leak_rate",
                    y="barrier",
                    color="phase",
                    orientation="h",
                )
                st.plotly_chart(fig_b, use_container_width=True)

            st.dataframe(
                barriers,
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
