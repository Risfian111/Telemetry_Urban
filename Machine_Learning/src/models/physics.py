"""Model daya baterai berbasis fisika, diidentifikasi dari data asli.

Persamaan (per kg massa efektif):
    coast : dv/dt = −(c0 + c2·v²)                 c0 ≈ Crr·g, c2 ≈ ½ρCdA/M
    burn  : P_in  = α·(a + c0 + c2·v²)·v + β       α = M/η [kg], β = rugi tetap saat burn [W]

- c0, c2 di-fit dari segmen COAST (arus ≈ 0) pada titik fix GPS → uji coast-down gratis dari data lomba.
- α, β di-fit per SEGMEN BURN pakai neraca energi (∫P dt vs Δ½v² + ∫(c0+c2v²)v dt), bukan per baris:
  akselerasi dari GPS 1 Hz terlalu bising untuk regresi per-baris (slope jadi bias ke nol).
- Parameter coast juga di-fit per lintasan (PPNS jauh lebih "berat" dari Pocan karena tikungan rapat).
- Parameter burn (α, β) juga di-fit per drivetrain (rasio gear/motor berubah antar sesi dan
  menentukan efisiensi).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

MIN_COAST_POINTS_PER_TRACK = 300
MIN_BURN_SEGMENTS_PER_DRIVETRAIN = 20


def _segments(mask: pd.Series) -> pd.Series:
    """ID segmen untuk baris berurutan dengan nilai mask yang sama."""
    return (mask != mask.shift()).cumsum()


def coast_points(df: pd.DataFrame, min_speed: float, min_seg_s: float) -> pd.DataFrame:
    """Titik fix GPS di dalam segmen coast yang cukup panjang (per run)."""
    out = []
    for _, g in df.groupby("run_id", sort=False):
        g = g.reset_index(drop=True)
        co = g["phase"] == "coast"
        seg = _segments(co)
        dur = g[co].groupby(seg[co])["t_s"].agg(lambda s: s.max() - s.min())
        ok_seg = seg.map(dur).fillna(0) >= min_seg_s
        sel = co & ok_seg & g["gps_fix"] & (g["speed_mps"] > min_speed)
        out.append(g.loc[sel, ["run_id", "track_id", "speed_mps", "accel_mps2"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["run_id", "track_id", "speed_mps", "accel_mps2"])


def burn_segments(df: pd.DataFrame, c0: float, c2: float, min_speed: float,
                  min_seg_s: float = 3.0) -> pd.DataFrame:
    """Ringkasan energi per segmen burn: E_in [J], x [J/kg], T [s]."""
    rows = []
    for rid, g in df.groupby("run_id", sort=False):
        g = g.reset_index(drop=True)
        dr = g["phase"] == "drive"
        seg = _segments(dr)
        for _, s in g[dr].groupby(seg[dr]):
            T = float(s["dt_s"].sum())
            v = s["speed_mps"].to_numpy()
            if T < min_seg_s or v.min() < min_speed:
                continue
            dt = s["dt_s"].to_numpy()
            rows.append({
                "run_id": rid,
                "drivetrain_id": s["drivetrain_id"].iloc[0] if "drivetrain_id" in s else "unknown",
                "T": T,
                "E": float((s["power_in_w"].to_numpy() * dt).sum()),
                "x": float((v[-1] ** 2 - v[0] ** 2) / 2 + ((c0 + c2 * v ** 2) * v * dt).sum()),
                "P_mean": float(s["power_in_w"].mean()),
            })
    return pd.DataFrame(rows)


def _fit_burn(seg: pd.DataFrame) -> tuple[float, float]:
    h = HuberRegressor(fit_intercept=False).fit(seg[["x", "T"]].to_numpy(), seg["E"].to_numpy())
    return float(h.coef_[0]), float(h.coef_[1])


def _fit_coast(points: pd.DataFrame) -> tuple[float, float]:
    h = HuberRegressor().fit(points[["speed_mps"]].to_numpy() ** 2, -points["accel_mps2"].to_numpy())
    # Secara fisika keduanya >= 0. Nilai negatif = noise → clip.
    return max(float(h.intercept_), 0.0), max(float(h.coef_[0]), 0.0)


@dataclass
class PhysicsPowerModel:
    c0: float = float("nan")
    c2: float = float("nan")
    alpha: float = float("nan")          # M/η [kg]
    beta: float = float("nan")           # [W]
    drive_threshold: float = 0.0         # x [W/kg] di atas ini dianggap burn (prediksi per baris)
    track_coast: dict[str, dict[str, float]] = field(default_factory=dict)
    drivetrain_burn: dict[str, dict[str, Any]] = field(default_factory=dict)
    burn_power_range_w: tuple[float, float] = (float("nan"), float("nan"))   # p5–p95 data latih
    accel_max_mps2: float = float("nan")  # p99 akselerasi saat burn (batas traksi/arus)
    n_coast_points: int = 0
    n_burn_segments: int = 0

    # --- fitting ---
    def fit(self, df: pd.DataFrame, min_speed: float = 2.0, min_coast_seg_s: float = 4.0
            ) -> "PhysicsPowerModel":
        pts = coast_points(df, min_speed, min_coast_seg_s)
        if len(pts) < 50:
            raise ValueError(f"Titik coast terlalu sedikit ({len(pts)}) untuk fit hambatan")
        self.c0, self.c2 = _fit_coast(pts)
        self.n_coast_points = len(pts)
        self.track_coast = {}
        for tid, g in pts.groupby("track_id"):
            if len(g) >= MIN_COAST_POINTS_PER_TRACK and tid != "unknown":
                c0, c2 = _fit_coast(g)
                self.track_coast[str(tid)] = {"c0": c0, "c2": c2, "n_points": int(len(g))}

        seg = burn_segments(df, self.c0, self.c2, min_speed)
        if len(seg) < 20:
            raise ValueError(f"Segmen burn terlalu sedikit ({len(seg)})")
        self.alpha, self.beta = _fit_burn(seg)
        self.n_burn_segments = len(seg)

        drv = df[(df["phase"] == "drive") & (df["speed_mps"] > min_speed)]
        self.burn_power_range_w = (float(drv["power_in_w"].quantile(0.05)),
                                   float(drv["power_in_w"].quantile(0.95)))
        self.accel_max_mps2 = float(drv["accel_mps2"].quantile(0.99))

        self.drivetrain_burn = {}
        if "drivetrain_id" in df:
            for did, g in seg.groupby("drivetrain_id"):
                if did == "unknown" or len(g) < MIN_BURN_SEGMENTS_PER_DRIVETRAIN:
                    continue
                a, b = _fit_burn(g)
                dd = drv[drv["drivetrain_id"] == did]
                self.drivetrain_burn[str(did)] = {
                    "alpha": a, "beta": b, "n_segments": int(len(g)),
                    "runs": sorted(g["run_id"].unique().tolist()),
                    "burn_power_range_w": [float(dd["power_in_w"].quantile(0.05)),
                                           float(dd["power_in_w"].quantile(0.95))],
                    "accel_max_mps2": float(dd["accel_mps2"].quantile(0.99)),
                }

        # Ambang burn/coast untuk prediksi per baris: dipilih yang meminimalkan MAE di data latih.
        mv = df[df["phase"] != "stop"]
        v, a, p = mv["speed_mps"].to_numpy(), mv["accel_mps2"].to_numpy(), mv["power_in_w"].to_numpy()
        best = (np.inf, 0.0)
        for thr in np.linspace(0.0, 3.0, 31):
            self.drive_threshold = float(thr)
            mae = float(np.mean(np.abs(self.predict_power(v, a) - p)))
            best = min(best, (mae, float(thr)))
        self.drive_threshold = best[1]
        return self

    # --- prediksi ---
    def coast_params(self, track: str | None = None) -> tuple[float, float]:
        if track and track in self.track_coast:
            t = self.track_coast[track]
            return t["c0"], t["c2"]
        return self.c0, self.c2

    def for_drivetrain(self, drivetrain: str | None) -> "PhysicsPowerModel":
        """Salinan model dengan α, β, rentang daya & akselerasi milik drivetrain tsb (jika ada)."""
        if not drivetrain or drivetrain not in self.drivetrain_burn:
            return self
        d = self.drivetrain_burn[drivetrain]
        m = PhysicsPowerModel.from_dict(self.to_dict())
        m.alpha, m.beta = d["alpha"], d["beta"]
        m.burn_power_range_w = tuple(d["burn_power_range_w"])
        m.accel_max_mps2 = d["accel_max_mps2"]
        return m

    def resist_accel(self, v, track: str | None = None):
        c0, c2 = self.coast_params(track)
        return c0 + c2 * np.asarray(v) ** 2

    def burn_power(self, v, a, track: str | None = None):
        """Daya baterai saat burn untuk (v, a) — dipakai simulator."""
        v = np.asarray(v, float)
        return self.alpha * (np.asarray(a) + self.resist_accel(v, track)) * v + self.beta

    def predict_power(self, v, a, track: str | None = None) -> np.ndarray:
        """Prediksi per baris dari jejak kecepatan: 0 saat coast, burn_power saat burn."""
        v = np.asarray(v, float)
        a = np.asarray(a, float)
        x = (a + self.resist_accel(v, track)) * v
        return np.where(x > self.drive_threshold, self.alpha * x + self.beta, 0.0)

    def predict_power_context(self, df: pd.DataFrame) -> np.ndarray:
        """Prediksi per baris memakai parameter lintasan (coast) & drivetrain (burn) milik tiap run."""
        out = np.zeros(len(df))
        keys = [c for c in ("track_id", "drivetrain_id") if c in df]
        if not keys:
            return self.predict_power(df["speed_mps"], df["accel_mps2"])
        for key, idx in df.groupby(keys).indices.items():
            key = key if isinstance(key, tuple) else (key,)
            ctx = dict(zip(keys, key))
            m = self.for_drivetrain(ctx.get("drivetrain_id"))
            g = df.iloc[idx]
            out[idx] = m.predict_power(g["speed_mps"], g["accel_mps2"], ctx.get("track_id"))
        return out

    # --- interface ala sklearn untuk dibandingkan dengan model ML ---
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_power(X[:, 0], X[:, 1])[:, None]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["burn_power_range_w"] = list(self.burn_power_range_w)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PhysicsPowerModel":
        d = dict(d)
        d["burn_power_range_w"] = tuple(d["burn_power_range_w"])
        return cls(**d)
