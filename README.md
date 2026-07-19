# Bullwhip Effect Simulator

> **Türkçe özet:** Bu proje, Perakendeci → Toptancı → Dağıtıcı → Fabrika
> şeklinde 4 kademeli bir tedarik zincirinde talep dalgalanmasının nasıl
> büyüyerek yukarı kademelere yayıldığını (bullwhip effect) simüle eder.
> Hau Lee'nin 4 klasik nedeni (talep sinyali işleme, sipariş gruplama,
> fiyat dalgalanması, kıtlık oyunu) parametre olarak açılıp kapatılabilir.
> Streamlit arayüzünde iki farklı sipariş politikası (naif vs. üstel
> düzeltme) karşılaştırılarak hangisinin dalgalanmayı azalttığı gösterilir.

## Quick Start

```bash
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt
python generate_data.py
streamlit run app/main.py
```

## Problem Statement

In multi-echelon supply chains, small fluctuations in end-customer demand
are repeatedly amplified as each tier forecasts, batches, and reorders —
so the factory at the top of the chain sees far more volatile orders than
the retailer's actual customers ever generated. This is the **bullwhip
effect** (Forrester, 1961; formalized with four causes by Lee,
Padmanabhan & Whang, 1997).

## Why It Matters

Bullwhip-driven order volatility forces every upstream tier to carry more
safety stock, run more expensive expedited production, and still stock out
more often than the underlying customer demand would require. Understanding
*which* of the four causes is driving the amplification in a given chain
— and that a smarter forecast alone can meaningfully dampen it — is
directly actionable for S&OP and inventory policy design.

## Method / Model

**Why a step-by-step (NumPy) simulation instead of SimPy's discrete-event
engine:** every tier in this model reviews and reorders on the same fixed
weekly cadence — there is no asynchronous arrival process to schedule
around, which is what discrete-event simulation is for. A plain weekly
loop over NumPy arrays is a more direct match for periodic-review
inventory policies, and it is trivially deterministic and easy to unit
test (see `tests/test_simulation.py`).

**Per tier, per week:**
1. Receive replenishment shipment placed `lead_time` weeks ago.
2. Observe incoming demand (external customer demand for the Retailer;
   the downstream tier's just-placed order for every other tier).
3. Ship what's available; unmet demand becomes **backlog**.
4. Forecast next period's demand from own demand history (naive /
   moving-average / exponential smoothing — pluggable policy).
5. Compute an order-up-to level: `target = forecast × (lead_time + 1) +
   z × σ(demand) × √(lead_time + 1)` (safety stock via service-level
   z-score).
6. Place `order = max(0, target − inventory_position)`, optionally rounded
   up to a batch size and inflated if the previous order wasn't fully
   filled (rationing/gaming).

**Simplifying assumption:** every tier's supplier has unconstrained
capacity — an order placed today always arrives in full after
`lead_time` weeks. Only the demand side can create a backlog. This
isolates the effect under study (how forecasting/batching/gaming amplify
*order* variance) from upstream stock-out cascades, which this model does
not need to also capture.

**The four bullwhip causes → simulation parameters:**

| Cause (Lee et al. 1997)      | Parameter |
|---|---|
| Demand signal processing | forecast policy: `naive` / `moving_average` / `exponential_smoothing` |
| Order batching | `TierConfig.batch_size > 1` |
| Price fluctuation | `generate_customer_demand(enable_price_fluctuation=True)` |
| Rationing / shortage gaming | `TierConfig.gaming_intensity > 0` |

**Bullwhip metric:** `Var(orders placed) / Var(demand observed)` per
tier — a ratio above 1 means this tier is amplifying variance relative to
what it saw come in.

## Architecture

```mermaid
flowchart LR
    D[src/demand.py<br/>synthetic customer demand] --> S
    S[src/simulation.py<br/>4-tier weekly loop] --> M[src/metrics.py<br/>bullwhip ratio]
    P[src/policies.py<br/>naive / MA / exp-smoothing] --> S
    S --> A[app/main.py<br/>Streamlit UI]
    M --> A
```

## Installation

```bash
git clone <this-repo>
cd 02-bullwhip-effect-simulator
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

## Usage

```bash
python generate_data.py --weeks 104 --seed 42     # sample demand series
streamlit run app/main.py                          # interactive dashboard
pytest -v                                           # test suite
```

## Example Output

With naive forecasting, an order batch size of 20, and a lead time of 2
weeks, the bundled 156-week sample shows the classic bullwhip pattern:
the Retailer's order variance is close to its observed demand variance,
while the Factory's order variance is several times larger — visible in
the dashboard's "orders per tier" line chart and bullwhip-ratio bar chart.
The **policy comparison** panel reruns the identical demand series with
exponential smoothing instead of naive forecasting and shows a lower
bullwhip ratio at every tier, isolating the demand-signal-processing
cause.

## Limitations

- All four tiers share one lead time / batch size in the UI (the engine
  supports per-tier configs, but the UI keeps it simple for demoing).
- Unconstrained upstream capacity assumption (see Method section) — no
  cascading upstream stock-outs.
- Weekly granularity only; no intra-week dynamics.

## Future Improvements

- Per-tier parameter editing in the UI (already supported by `TierConfig`).
- Model upstream capacity constraints to study stock-out cascades.
- Add an (s, S) periodic-review policy as a third comparison point.
