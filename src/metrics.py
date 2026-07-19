"""Bullwhip-effect metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation import SimulationResult


def bullwhip_ratio(orders_placed: np.ndarray, demand_received: np.ndarray) -> float:
    """Computes the bullwhip metric: Var(orders placed) / Var(demand received).

    A ratio > 1 means this tier's order variance is amplified relative to
    the demand it observed -- the signature of the bullwhip effect. Uses
    the first ``min(len)`` points of the (possibly warm-up-affected) series
    with population variance (ddof=0).

    Args:
        orders_placed: Time series of quantities ordered by the tier.
        demand_received: Time series of demand observed by the tier.

    Returns:
        The variance ratio. Returns ``inf`` if demand variance is zero and
        order variance is not, and 1.0 if both are zero.
    """
    var_orders = float(np.var(orders_placed))
    var_demand = float(np.var(demand_received))
    if var_demand == 0.0:
        return float("inf") if var_orders > 0 else 1.0
    return var_orders / var_demand


def bullwhip_by_tier(result: SimulationResult, warmup: int = 0) -> pd.DataFrame:
    """Computes the bullwhip ratio for every tier in a simulation result.

    Args:
        result: Output of :func:`src.simulation.run_simulation`.
        warmup: Number of initial weeks to discard before computing
            variances, to avoid transient start-up effects.

    Returns:
        A DataFrame with columns [tier, bullwhip_ratio].
    """
    rows = []
    for tier in result.tiers:
        orders = tier.orders_placed[warmup:]
        demand = tier.demand_received[warmup:]
        rows.append({"tier": tier.name, "bullwhip_ratio": bullwhip_ratio(orders, demand)})
    return pd.DataFrame(rows)
