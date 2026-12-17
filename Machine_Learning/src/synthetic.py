"""Generator log VESC SINTETIS dari parameter fisika yang diketahui.

Dipakai bersama oleh tes (tests/conftest.py) dan perintah demo (`python main.py demo`).
Data ini BUKAN data mobil: setiap keluaran yang memakainya diberi label SYNTHETIC dan tidak boleh
diaktifkan sebagai strategi live (lihat src/inference/predictor.py).

Format meniru log VESC Tool asli (inspeksi Des 2026):
- delimiter ';', `ms_today` = milidetik sejak tengah malam (jam VESC),
- `gnss_posTime` = waktu fix GPS dalam ms-of-day (sama seperti log asli), fix 1 Hz,
- `gnss_gVel` [m/s] diulang di baris VESC di antara fix,
- `speed_meters_per_sec` sengaja salah skala (×3.1) seperti VESC asli yang setting rodanya tak konsisten.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Parameter "kebenaran" yang dipakai membangkitkan data — tes memeriksa fitting menemukannya kembali.
TRUE = {"c0": 0.06, "c2": 0.0004, "alpha": 140.0, "beta": 150.0}
SYNTHETIC_LABEL = "SYNTHETIC"


def simulate_run(seed: int = 0, duration_s: float = 900, dt: float = 0.1, p_burn: float = 500.0,
                 v_low: float = 5.5, v_high: float = 7.5, start_ms: float = 36_000_000,
                 lat0: float = -7.35, lon0: float = 112.7894) -> pd.DataFrame:
    """Satu run pulse-and-glide sintetis (deterministik untuk seed yang sama)."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s / dt))
    v, burn = 0.0, True
    rows, wh = [], 0.0
    gps_v, gps_t = 0.0, -1.0
    x_m = 0.0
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
        x_m += v * dt
        volt = 58.5 + rng.normal(0, 0.05)
        i_in = p / volt
        wh += p * dt / 3600
        if t - gps_t >= 1.0 - 1e-9:              # fix GPS baru tiap 1 s
            gps_t, gps_v = t, max(v + rng.normal(0, 0.02), 0.0)
        duty = 0.6 if p > 0 else 0.0
        erpm = 700 * v if p > 0 else 0.0
        # posisi: lingkaran besar (keliling ~1 km) supaya koordinat bergerak sesuai kecepatan
        ang = x_m / 160.0
        ms_today = (start_ms + t * 1000) % 86_400_000
        pos_ms = (start_ms + gps_t * 1000) % 86_400_000
        rows.append({
            "ms_today": round(ms_today), "input_voltage": volt, "current_in": i_in,
            "current_motor": i_in / duty if duty else 0.0, "duty_cycle": duty, "erpm": erpm,
            "watt_hours_used": wh, "watt_hours_charged": 0.0,
            "gnss_posTime": round(pos_ms), "gnss_gVel": gps_v,
            "gnss_lat": lat0 + 1.44e-3 * np.sin(ang), "gnss_lon": lon0 + 1.44e-3 * np.cos(ang),
            "gnss_hAcc": 0.8,
            "speed_meters_per_sec": v * 3.1,
        })
    return pd.DataFrame(rows)


def write_vesc_csv(df: pd.DataFrame, p: Path) -> Path:
    df.to_csv(p, sep=";", index=False)
    return p


def write_synthetic_raw(out_dir: Path, n_runs: int = 6, duration_s: float = 900) -> list[Path]:
    """n_runs run sintetis deterministik (daya burn berbeda per run) ke out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i in range(n_runs):
        name = f"{SYNTHETIC_LABEL}_run_{i}.csv"
        files.append(write_vesc_csv(simulate_run(seed=i, duration_s=duration_s, p_burn=420 + 30 * i),
                                    out_dir / name))
    return files
