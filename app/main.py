"""Streamlit dashboard for the bullwhip-effect supply chain simulator.

Run with:
    streamlit run app/main.py
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.demand import generate_customer_demand
from src.metrics import bullwhip_by_tier
from src.policies import (
    exponential_smoothing_forecast,
    moving_average_forecast,
    naive_forecast,
)
from src.simulation import TIER_NAMES, TierConfig, run_simulation

st.set_page_config(page_title="Bullwhip Effect Simulator", layout="wide")

st.title("📈 Bullwhip Effect Simulator")
st.caption(
    "4-tier supply chain (Retailer → Wholesaler → Distributor → Factory). "
    "Toggle Hau Lee's 4 bullwhip causes and watch order variance amplify upstream."
)

with st.sidebar:
    st.header("Customer demand")
    weeks = st.slider("Simulation length (weeks)", 26, 260, 156, step=13)
    seed = st.number_input("Random seed", value=42, step=1)
    base_demand = st.slider("Base demand", 20, 300, 100)
    noise_std = st.slider("Demand noise (std dev)", 0, 60, 20)
    trend = st.slider("Trend (units/week)", -2.0, 2.0, 0.0, step=0.1)

    st.header("Bullwhip causes")
    forecast_choice = st.selectbox(
        "1. Forecast policy (demand signal processing)",
        ["naive", "moving_average", "exponential_smoothing"],
        index=0,
    )
    if forecast_choice == "moving_average":
        ma_window = st.slider("Moving average window", 2, 12, 4)
    if forecast_choice == "exponential_smoothing":
        alpha = st.slider("Smoothing alpha", 0.05, 0.9, 0.3)

    batch_size = st.slider("2. Order batch size", 1, 50, 1)

    enable_promo = st.checkbox("3. Price fluctuation (periodic promotions)")
    if enable_promo:
        promo_interval = st.slider("Promo every N weeks", 4, 26, 12)
        promo_multiplier = st.slider("Promo demand multiplier", 1.1, 3.0, 1.8)

    gaming_intensity = st.slider("4. Rationing / shortage gaming intensity", 0.0, 1.0, 0.0)

    st.header("Chain parameters")
    lead_time = st.slider("Lead time (weeks, all tiers)", 1, 6, 2)
    safety_z = st.slider("Safety stock z-score", 0.0, 3.0, 1.0)


def _forecast_fn():
    if forecast_choice == "naive":
        return naive_forecast
    if forecast_choice == "moving_average":
        return partial(moving_average_forecast, window=ma_window)
    return partial(exponential_smoothing_forecast, alpha=alpha)


def _configs():
    return [
        TierConfig(
            name=n,
            lead_time=lead_time,
            batch_size=batch_size,
            safety_z=safety_z,
            gaming_intensity=gaming_intensity,
            initial_inventory=base_demand,
            initial_pipeline_qty=base_demand,
        )
        for n in TIER_NAMES
    ]


def _demand():
    kwargs = dict(
        weeks=weeks,
        seed=int(seed),
        base=base_demand,
        trend=trend,
        noise_std=noise_std,
    )
    if enable_promo:
        kwargs.update(
            enable_price_fluctuation=True,
            promo_interval=promo_interval,
            promo_multiplier=promo_multiplier,
        )
    return generate_customer_demand(**kwargs)


if st.button("Run simulation", type="primary"):
    demand = _demand()
    result = run_simulation(demand, _configs(), _forecast_fn())
    st.session_state["result"] = result
    st.session_state["demand"] = demand

if "result" in st.session_state:
    result = st.session_state["result"]

    st.subheader("Orders placed per tier over time")
    fig = go.Figure()
    for tier in result.tiers:
        fig.add_trace(go.Scatter(y=tier.orders_placed, mode="lines", name=tier.name))
    fig.update_layout(xaxis_title="Week", yaxis_title="Units ordered")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Bullwhip ratio by tier — Var(orders) / Var(demand observed)")
    bw = bullwhip_by_tier(result, warmup=min(20, weeks // 4))
    fig2 = px.bar(bw, x="tier", y="bullwhip_ratio", text="bullwhip_ratio")
    fig2.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig2.add_hline(y=1.0, line_dash="dash", annotation_text="no amplification")
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(bw, use_container_width=True)

    st.subheader("Inventory & backlog (Retailer)")
    retailer = result.by_name("Retailer")
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(y=retailer.on_hand, name="On-hand inventory"))
    fig3.add_trace(go.Scatter(y=retailer.backlog, name="Backlog"))
    fig3.update_layout(xaxis_title="Week")
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("Set parameters in the sidebar and click **Run simulation**.")

st.divider()
st.subheader("Policy comparison experiment: naive vs. exponential smoothing")
st.caption(
    "Runs the same demand series through the chain twice, changing only the "
    "forecast policy, to isolate the demand-signal-processing bullwhip cause."
)
if st.button("Run policy comparison"):
    demand = _demand()
    base_cfg = _configs()
    result_naive = run_simulation(demand, base_cfg, naive_forecast)
    result_smooth = run_simulation(
        demand, _configs(), partial(exponential_smoothing_forecast, alpha=0.3)
    )
    bw_naive = bullwhip_by_tier(result_naive, warmup=min(20, weeks // 4))
    bw_naive["policy"] = "naive"
    bw_smooth = bullwhip_by_tier(result_smooth, warmup=min(20, weeks // 4))
    bw_smooth["policy"] = "exponential_smoothing"
    comparison = pd.concat([bw_naive, bw_smooth], ignore_index=True)

    fig4 = px.bar(comparison, x="tier", y="bullwhip_ratio", color="policy", barmode="group")
    fig4.add_hline(y=1.0, line_dash="dash")
    st.plotly_chart(fig4, use_container_width=True)

    factory_naive = bw_naive[bw_naive["tier"] == "Factory"]["bullwhip_ratio"].iloc[0]
    factory_smooth = bw_smooth[bw_smooth["tier"] == "Factory"]["bullwhip_ratio"].iloc[0]
    winner = "exponential smoothing" if factory_smooth <= factory_naive else "naive"
    st.success(
        f"At the Factory tier: naive ratio = {factory_naive:.2f}, "
        f"exponential smoothing ratio = {factory_smooth:.2f} → "
        f"**{winner}** reduces the bullwhip effect here."
    )
