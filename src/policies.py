"""Demand forecasting policies used by each supply-chain tier to decide how
much to reorder.

Two policies are provided so the simulator can demonstrate Hau Lee's
"demand signal processing" bullwhip cause: naive forecasting (using only
the most recent observation) overreacts to noise, while a smoothed
forecast dampens it.
"""

from __future__ import annotations

import numpy as np


def naive_forecast(history: list[float], default: float = 100.0) -> float:
    """Forecasts next-period demand as simply the last observed demand.

    Args:
        history: Observed demand history, oldest first.
        default: Value to return if history is empty.

    Returns:
        The forecasted demand for the next period.
    """
    return float(history[-1]) if history else default


def moving_average_forecast(
    history: list[float], window: int = 4, default: float = 100.0
) -> float:
    """Forecasts next-period demand as the mean of the last ``window`` periods.

    Args:
        history: Observed demand history, oldest first.
        window: Number of most recent periods to average over.
        default: Value to return if history is empty.

    Returns:
        The forecasted demand for the next period.
    """
    if not history:
        return default
    return float(np.mean(history[-window:]))


def exponential_smoothing_forecast(
    history: list[float], alpha: float = 0.3, default: float = 100.0
) -> float:
    """Forecasts next-period demand via simple exponential smoothing.

    Recomputes the smoothed level over the full history each call:
    ``F_1 = history[0]``, ``F_t = alpha * history[t-1] + (1 - alpha) * F_{t-1}``.

    Args:
        history: Observed demand history, oldest first.
        alpha: Smoothing factor in (0, 1]; higher weights recent data more.
        default: Value to return if history is empty.

    Returns:
        The forecasted demand for the next period.
    """
    if not history:
        return default
    level = float(history[0])
    for obs in history[1:]:
        level = alpha * obs + (1 - alpha) * level
    return level


FORECASTERS = {
    "naive": naive_forecast,
    "moving_average": moving_average_forecast,
    "exponential_smoothing": exponential_smoothing_forecast,
}
