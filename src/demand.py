"""Synthetic end-customer demand generation.

Produces a reproducible weekly demand series with an optional trend,
seasonality, Gaussian noise, and periodic promotional spikes (used to model
the "price fluctuation" bullwhip cause: customers forward-buy during
promotions).
"""

from __future__ import annotations

import numpy as np


def generate_customer_demand(
    weeks: int,
    seed: int = 42,
    base: float = 100.0,
    trend: float = 0.0,
    season_amp: float = 0.0,
    season_period: int = 52,
    noise_std: float = 10.0,
    enable_price_fluctuation: bool = False,
    promo_interval: int = 12,
    promo_multiplier: float = 1.8,
) -> np.ndarray:
    """Generates a synthetic weekly customer demand series.

    Args:
        weeks: Number of weeks to simulate.
        seed: Random seed for reproducibility.
        base: Baseline weekly demand level.
        trend: Linear growth in demand per week.
        season_amp: Amplitude of a sinusoidal seasonal component.
        season_period: Period (in weeks) of the seasonal cycle.
        noise_std: Standard deviation of additive Gaussian noise.
        enable_price_fluctuation: If True, injects periodic promotional
            demand spikes every ``promo_interval`` weeks.
        promo_interval: Weeks between promotions (if enabled).
        promo_multiplier: Demand multiplier during a promotion week.

    Returns:
        A 1-D numpy array of length ``weeks`` with non-negative demand
        values.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(weeks)

    demand = base + trend * t
    if season_amp:
        demand = demand + season_amp * np.sin(2 * np.pi * t / season_period)
    demand = demand + rng.normal(0, noise_std, size=weeks)

    if enable_price_fluctuation:
        promo_weeks = (t % promo_interval) == 0
        demand[promo_weeks] *= promo_multiplier

    return np.clip(demand, a_min=0.0, a_max=None)
