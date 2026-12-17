"""Fixture data sintetis berformat log VESC, dibangkitkan dari parameter fisika yang DIKETAHUI."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_settings

TRUE = {"c0": 0.06, "c2": 0.0004, "alpha": 140.0, "beta": 150.0}


def simulate_run(seed: int = 0, duration_s: float = 900, dt: float = 0.1, p_burn: float = 500.0,
                 v_low: float = 5.5, v_high: float = 7.5, start_ms: float = 36_000_000,
                 lat0: float = -7.35, lon0: float = 112.7894) -> pd.DataFrame:
    """Pulse-and-glide sintetis; GPS 1 Hz dengan noise kecil; kolom ala VESC."""
    rng = np.random.default_rng(seed)
    n = int(duration_s / dt)
    v, burn = 0.0, True
    rows, wh = [], 0.0
    gps_v, gps_t = 0.0, -1.0
    for k in range(n):
        t = k * dt
        r = TRUE["c0"] + TRUE["c2"] * v * v
        if burn:
            vv = max(v, 0.3)
            a = min((p_burn - TRUE["beta"]) / (TRUE["alpha"] * vv) - r, 1.0)
            p = TRUE["alpha"] * (a + r) * vv + TRUE["beta"]
            if v >= v_high:
                burn = False
        else:
            a, p = -r, 0.0
            if v <= v_low:
                burn = True
        v = max(v + a * dt, 0.0)
        volt = 58.5 + rng.normal(0, 0.05)
        i_in = p / volt
        wh += p * dt / 3600
        if t - gps_t >= 1.0 - 1e-9:              # fix GPS baru tiap 1 s
            gps_t, gps_v = t, v + rng.normal(0, 0.02)
        duty = 0.6 if p > 0 else 0.0
        erpm = 700 * v if p > 0 else 0.0
        rows.append({
            "ms_today": start_ms + t * 1000, "input_voltage": volt, "current_in": i_in,
            "current_motor": i_in / duty if duty else 0.0, "duty_cycle": duty, "erpm": erpm,
            "watt_hours_used": wh, "gnss_posTime": round(gps_t, 3), "gnss_gVel": gps_v,
            "gnss_lat": lat0 + 1e-5 * np.sin(t / 60), "gnss_lon": lon0 + 1e-5 * np.cos(t / 60),
            "speed_meters_per_sec": v * 3.1,      # sengaja salah skala, seperti VESC asli
        })
    return pd.DataFrame(rows)


def write_vesc_csv(df: pd.DataFrame, p: Path) -> Path:
    df.to_csv(p, sep=";", index=False)
    return p


@pytest.fixture
def cfg():
    return copy.deepcopy(load_settings())


@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    for i in range(6):
        write_vesc_csv(simulate_run(seed=i, p_burn=420 + 30 * i), d / f"run_{i}.csv")
    return d
