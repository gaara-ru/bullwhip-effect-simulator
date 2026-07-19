"""Four-tier supply chain bullwhip-effect simulation engine.

Models a Retailer -> Wholesaler -> Distributor -> Factory chain using a
step-by-step (weekly, periodic-review) simulation rather than a
continuous-time discrete-event engine: every tier reviews and reorders on
the same fixed weekly cadence, so a plain array/loop simulation is a more
direct, more easily-tested match for the process than SimPy's
event-scheduling model would be (there is no asynchronous arrival process
to schedule around).

Simplifying assumption (documented, not hidden): every tier's supplier is
assumed to have unconstrained production/shipping capacity, so an order
placed today always arrives in full after that tier's ``lead_time`` weeks.
Only the *demand side* can create a backlog (a tier's on-hand inventory can
be insufficient to fully ship what its customer ordered). This isolates the
effect under study -- how forecasting, batching, and gaming amplify order
variance -- from a second, separate phenomenon (upstream stock-out
cascades), which a from-scratch portfolio model does not need to also
capture to make its point.

The four classic bullwhip-effect causes (Lee, Padmanabhan & Whang, 1997)
map onto simulation parameters:
    1. Demand signal processing -> choice of forecast policy (naive vs.
       smoothed) in ``policies.py``.
    2. Order batching        -> ``TierConfig.batch_size > 1``.
    3. Price fluctuation      -> ``generate_customer_demand(...,
       enable_price_fluctuation=True)`` injects promotional demand spikes.
    4. Rationing / shortage gaming -> ``TierConfig.gaming_intensity > 0``
       inflates orders after an unfilled order (fear of future shortage).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.policies import naive_forecast

TIER_NAMES = ("Retailer", "Wholesaler", "Distributor", "Factory")


@dataclass
class TierConfig:
    """Configuration for a single supply-chain tier.

    Attributes:
        name: Tier label, e.g. "Retailer".
        lead_time: Weeks between placing a replenishment order and
            receiving it in full (see module-level simplifying assumption).
        batch_size: Orders are rounded up to a multiple of this quantity.
            1 disables order batching.
        safety_z: Safety-stock z-score multiplier applied to recent demand
            standard deviation.
        gaming_intensity: 0 disables rationing/gaming. Above 0, an
            unfilled order in the previous week inflates this week's order
            by up to this fraction (scaled by the shortfall).
        initial_inventory: Starting on-hand inventory.
        initial_pipeline_qty: Quantity assumed to already be "in transit"
            for each of the first ``lead_time`` weeks, so the simulation
            starts near steady state instead of with an artificial stockout.
    """

    name: str
    lead_time: int = 2
    batch_size: int = 1
    safety_z: float = 1.0
    gaming_intensity: float = 0.0
    initial_inventory: float = 100.0
    initial_pipeline_qty: float = 100.0

    def __post_init__(self) -> None:
        if self.lead_time < 1:
            raise ValueError("lead_time must be >= 1 (use 1 for 'same-week' delivery)")


@dataclass
class TierResult:
    """Time series recorded for one tier over the simulation horizon."""

    name: str
    demand_received: np.ndarray
    orders_placed: np.ndarray
    on_hand: np.ndarray
    backlog: np.ndarray
    fill_rate: np.ndarray


@dataclass
class SimulationResult:
    """Full simulation output: one :class:`TierResult` per tier, in chain order."""

    tiers: list[TierResult] = field(default_factory=list)

    def by_name(self, name: str) -> TierResult:
        """Looks up a tier's result by name."""
        return next(t for t in self.tiers if t.name == name)


def _forecast_default(forecast_fn, history, default):
    try:
        return forecast_fn(history, default=default)
    except TypeError:
        return forecast_fn(history)


def run_simulation(
    customer_demand: np.ndarray,
    tier_configs: list[TierConfig] | None = None,
    forecast_fn=naive_forecast,
) -> SimulationResult:
    """Runs the 4-tier bullwhip simulation over the given demand series.

    Args:
        customer_demand: External end-customer weekly demand series (this
            is what the Retailer observes).
        tier_configs: One :class:`TierConfig` per tier, in chain order
            (Retailer, Wholesaler, Distributor, Factory). Defaults to four
            identical tiers with lead_time=2.
        forecast_fn: A forecasting function from ``src.policies`` with
            signature ``fn(history, default=...) -> float``, used by every
            tier to predict next-period demand from its own observed
            demand history.

    Returns:
        A :class:`SimulationResult` with one time series per tier.
    """
    if tier_configs is None:
        tier_configs = [TierConfig(name=n) for n in TIER_NAMES]

    weeks = len(customer_demand)

    on_hand = [cfg.initial_inventory for cfg in tier_configs]
    backlog = [0.0 for _ in tier_configs]
    pipeline = [
        deque([cfg.initial_pipeline_qty] * cfg.lead_time, maxlen=cfg.lead_time)
        for cfg in tier_configs
    ]
    demand_history: list[list[float]] = [[] for _ in tier_configs]
    prev_fill_rate = [1.0 for _ in tier_configs]

    demand_received = [np.zeros(weeks) for _ in tier_configs]
    orders_placed = [np.zeros(weeks) for _ in tier_configs]
    on_hand_series = [np.zeros(weeks) for _ in tier_configs]
    backlog_series = [np.zeros(weeks) for _ in tier_configs]
    fill_rate_series = [np.zeros(weeks) for _ in tier_configs]

    upstream_incoming_demand = None  # order placed this week by the tier below

    for t in range(weeks):
        for i, cfg in enumerate(tier_configs):
            # 1. Receive replenishment scheduled `lead_time` weeks ago.
            arriving = pipeline[i].popleft()
            on_hand[i] += arriving

            # 2. This tier's incoming demand: external for the retailer,
            #    otherwise the order the downstream tier just placed.
            incoming = float(customer_demand[t]) if i == 0 else upstream_incoming_demand

            # 3-6. Ship what we can; unmet demand becomes backlog.
            total_demand = incoming + backlog[i]
            shipped = min(on_hand[i], total_demand)
            on_hand[i] -= shipped
            backlog[i] = total_demand - shipped
            fill_rate = shipped / total_demand if total_demand > 0 else 1.0

            demand_history[i].append(incoming)

            # 7-9. Forecast and compute order-up-to level with safety stock.
            forecast = _forecast_default(forecast_fn, demand_history[i], cfg.initial_inventory)
            recent = demand_history[i][-8:]
            demand_std = float(np.std(recent)) if len(recent) > 1 else 0.0
            safety_stock = cfg.safety_z * demand_std * math.sqrt(cfg.lead_time + 1)
            target_level = forecast * (cfg.lead_time + 1) + safety_stock

            inventory_position = on_hand[i] + sum(pipeline[i]) - backlog[i]
            raw_order = max(0.0, target_level - inventory_position)

            # Rationing/shortage gaming: inflate orders after a shortfall.
            if cfg.gaming_intensity > 0 and prev_fill_rate[i] < 1.0:
                raw_order *= 1 + cfg.gaming_intensity * (1 - prev_fill_rate[i])

            # Order batching: round up to a multiple of batch_size.
            if cfg.batch_size > 1:
                order = math.ceil(raw_order / cfg.batch_size) * cfg.batch_size
            else:
                order = raw_order

            pipeline[i].append(order)
            prev_fill_rate[i] = fill_rate

            demand_received[i][t] = incoming
            orders_placed[i][t] = order
            on_hand_series[i][t] = on_hand[i]
            backlog_series[i][t] = backlog[i]
            fill_rate_series[i][t] = fill_rate

            upstream_incoming_demand = order

    tiers = [
        TierResult(
            name=cfg.name,
            demand_received=demand_received[i],
            orders_placed=orders_placed[i],
            on_hand=on_hand_series[i],
            backlog=backlog_series[i],
            fill_rate=fill_rate_series[i],
        )
        for i, cfg in enumerate(tier_configs)
    ]
    return SimulationResult(tiers=tiers)
