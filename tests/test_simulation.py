"""Tests for the bullwhip-effect supply chain simulation engine."""

from __future__ import annotations

import numpy as np
import pytest

from src.demand import generate_customer_demand
from src.metrics import bullwhip_by_tier, bullwhip_ratio
from src.policies import exponential_smoothing_forecast, naive_forecast
from src.simulation import TierConfig, run_simulation


def _default_configs(**overrides) -> list[TierConfig]:
    names = ("Retailer", "Wholesaler", "Distributor", "Factory")
    return [TierConfig(name=n, **overrides) for n in names]


def test_simulation_is_reproducible_with_a_fixed_seed():
    """Same seed + same config must produce bit-identical results."""
    demand = generate_customer_demand(weeks=52, seed=7, noise_std=15)

    result_a = run_simulation(demand, _default_configs(lead_time=2), naive_forecast)
    result_b = run_simulation(demand, _default_configs(lead_time=2), naive_forecast)

    for tier_a, tier_b in zip(result_a.tiers, result_b.tiers):
        np.testing.assert_array_equal(tier_a.orders_placed, tier_b.orders_placed)
        np.testing.assert_array_equal(tier_a.on_hand, tier_b.on_hand)


def test_on_hand_inventory_never_goes_negative():
    """Physical on-hand inventory is capped by shipments -- it must never be negative,
    even under high demand noise and a very lean initial inventory."""
    demand = generate_customer_demand(weeks=104, seed=3, base=100, noise_std=40)
    configs = _default_configs(lead_time=2, initial_inventory=20.0, initial_pipeline_qty=50.0)

    result = run_simulation(demand, configs, naive_forecast)

    for tier in result.tiers:
        assert (tier.on_hand >= -1e-9).all(), f"{tier.name} on_hand went negative"


def test_bullwhip_ratio_matches_manual_variance_calculation():
    """Sanity-check the metric against a hand-computed variance ratio."""
    demand = np.array([10.0, 10.0, 10.0, 10.0])  # var = 0
    orders = np.array([10.0, 10.0, 10.0, 10.0])  # var = 0 too -> ratio defined as 1.0
    assert bullwhip_ratio(orders, demand) == pytest.approx(1.0)

    demand2 = np.array([10.0, 20.0, 10.0, 20.0])  # var = 25
    orders2 = np.array([0.0, 50.0, 0.0, 50.0])  # var = 625 -> ratio = 25
    assert bullwhip_ratio(orders2, demand2) == pytest.approx(25.0)


def test_bullwhip_by_tier_amplifies_upstream_under_naive_policy():
    """With naive forecasting and order batching, upstream tiers should show
    a bullwhip ratio >= 1 (order variance amplified relative to demand seen),
    which is the whole phenomenon this project demonstrates."""
    demand = generate_customer_demand(weeks=156, seed=11, base=100, noise_std=20)
    configs = _default_configs(lead_time=2, batch_size=20)

    result = run_simulation(demand, configs, naive_forecast)
    bw = bullwhip_by_tier(result, warmup=20)

    factory_ratio = bw[bw["tier"] == "Factory"]["bullwhip_ratio"].iloc[0]
    assert factory_ratio >= 1.0


def test_exponential_smoothing_reduces_bullwhip_vs_naive_for_same_seed():
    """The whole point of demand-signal-processing as a bullwhip cause: a
    smoothed forecast should not amplify order variance more than a naive
    last-period forecast, for the same demand series and chain config."""
    demand = generate_customer_demand(weeks=156, seed=11, base=100, noise_std=20)
    configs_naive = _default_configs(lead_time=2)
    configs_smooth = _default_configs(lead_time=2)

    result_naive = run_simulation(demand, configs_naive, naive_forecast)
    result_smooth = run_simulation(
        demand,
        configs_smooth,
        lambda h, default=100.0: exponential_smoothing_forecast(h, alpha=0.3, default=default),
    )

    bw_naive = bullwhip_by_tier(result_naive, warmup=20)
    bw_smooth = bullwhip_by_tier(result_smooth, warmup=20)

    naive_factory = bw_naive[bw_naive["tier"] == "Factory"]["bullwhip_ratio"].iloc[0]
    smooth_factory = bw_smooth[bw_smooth["tier"] == "Factory"]["bullwhip_ratio"].iloc[0]

    assert smooth_factory <= naive_factory
