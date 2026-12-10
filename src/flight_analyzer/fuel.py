"""Fuel use on observed intervals and simulated remaining-mass projection."""

import numpy as np
import pandas as pd

from .models import future_rows
from .telemetry import Flight


def interval_summary(dt, distance, mass, percent, volume=None):
    def total(values):
        return float(np.nansum(values)) if np.isfinite(values).any() else None

    coverage = float(dt[np.isfinite(mass)].sum())
    consumed = total(mass)
    overlap = np.isfinite(distance) & np.isfinite(mass)
    nm, kg = distance[overlap].sum(), mass[overlap].sum()
    result = {
        "duration_s": float(dt.sum()),
        "distance_nm": total(distance),
        "distance_coverage_s": float(dt[np.isfinite(distance)].sum()),
        "fuel_used_kg": consumed,
        "mean_fuel_rate_kg_h": 3600 * consumed / coverage
        if coverage and consumed is not None
        else None,
        "fuel_coverage_s": coverage,
        "fuel_used_pct_points": total(percent),
        "fuel_pct_coverage_s": float(dt[np.isfinite(percent)].sum()),
        "efficiency_coverage_s": float(dt[overlap].sum()),
        "efficiency_nm_per_kg": float(nm / kg) if kg > 0 else None,
        "fuel_kg_per_nm": float(kg / nm) if nm > 0 else None,
    }

    if volume is not None:
        paired = np.isfinite(distance) & np.isfinite(volume)
        gallons = float(volume[paired].sum())
        result.update(
            flow_burn_gal=total(volume),
            flow_coverage_s=float(dt[np.isfinite(volume)].sum()),
            efficiency_volume_coverage_s=float(dt[paired].sum()),
            efficiency_nm_per_gal=float(distance[paired].sum() / gallons) if gallons > 0 else None,
        )
    return result


def forecast_remaining(flight: Flight, result: pd.DataFrame, horizon_s: float) -> None:
    if flight.source != "synthetic" or not {"fuel_kg", "fuel_rate"} <= set(flight.frame):
        return
    origin, target = future_rows(flight.frame.time.to_numpy(), horizon_s)
    mass = flight.frame.fuel_kg.to_numpy()
    flow = flight.frame.fuel_rate.to_numpy()[origin]
    predicted_flow = result.expected_fuel_rate.to_numpy()[target]
    predicted_mass = mass[origin] - (flow + predicted_flow) * horizon_s / 7200
    predicted_mass[(flow < 0) | (predicted_flow < 0) | (predicted_mass < 0)] = np.nan
    expected = np.full(len(result), np.nan)
    expected[target] = predicted_mass
    result["expected_fuel_kg"] = expected
    result["fuel_kg_residual"] = mass - expected
