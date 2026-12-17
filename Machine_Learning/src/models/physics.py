"""Model daya baterai berbasis fisika, diidentifikasi dari data asli.

Persamaan (per kg massa efektif):
    coast : dv/dt = −(c0 + c2·v²)                 c0 ≈ Crr·g, c2 ≈ ½ρCdA/M
    burn  : P_in  = α·(a + c0 + c2·v²)·v + β       α = M/η [kg], β = rugi tetap saat burn [W]

- c0, c2 di-fit dari segmen COAST (arus ≈ 0) pada titik fix GPS → uji coast-down dari data lomba.
- α, β di-fit per SEGMEN BURN dengan neraca energi pada interval yang SAMA:
      Σ P̄·dt = α·[Δ(v²/2) + Σ r(v̄)·v̄·dt] + β·Σdt
  (akselerasi GPS 1 Hz terlalu bising untuk regresi per baris — slope bias ke nol).
- Segmen tidak pernah melintasi gap/baris yang dibuang (kolom `block_id` dari ingest).
- Hambatan saat fit burn: `pooled` (c0,c2 gabungan) atau `track` (c0,c2 lintasan run tsb, fallback
  pooled bila lintasan tak cukup data). Keduanya dihitung dan dibandingkan di `fit_report`.
- Ketidakpastian: bootstrap per RUN (resampling run, bukan baris).
- α = M/η: tanpa massa aktual, efisiensi drivetrain TIDAK bisa disimpulkan dari α saja.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

MIN_COAST_POINTS_PER_TRACK = 300
MIN_BURN_SEGMENTS_PER_DRIVETRAIN = 20
MIN_BURN_SEGMENTS = 20


def _blocks(df: pd.DataFrame):
    keys = ["run_id", "block_id"] if "block_id" in df else ["run_id"]
    return df.groupby(keys, sort=False)


def _segments(mask: pd.Series) -> pd.Series:
    """ID segmen untuk baris berurutan dengan nilai mask yang sama."""
    return (mask != mask.shift()).cumsum()


def coast_points(df: pd.DataFrame, min_speed: float, min_seg_s: float) -> pd.DataFrame:
    """Titik fix GPS di dalam segmen coast yang cukup panjang (tidak melintasi gap)."""
    out = []
    for _, g in _blocks(df):
        g = g.reset_index(drop=True)
        co = g["phase"] == "coast"
        if not co.any():
            continue
        seg = _segments(co)
        dur = g[co].groupby(seg[co])["t_s"].agg(lambda s: s.max() - s.min())
        ok_seg = seg.map(dur).fillna(0) >= min_seg_s
        sel = co & ok_seg & g["gps_fix"].astype(bool) & (g["speed_mps"] > min_speed)
        out.append(g.loc[sel, ["run_id", "track_id", "speed_mps", "accel_mps2"]])
    cols = ["run_id", "track_id", "speed_mps", "accel_mps2"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def burn_segments(df: pd.DataFrame, min_speed: float, min_seg_s: float = 3.0) -> pd.DataFrame:
    """Ringkasan per segmen burn, linear dalam (c0, c2) sehingga x bisa dihitung untuk hambatan apa pun:

        x = ke + c0·S1 + c2·S3,   ke = Δ(v²/2),  S1 = Σ v̄·dt,  S3 = Σ v̄³·dt
        E = Σ P̄·dt [J],           T = Σ dt [s]
    """
    rows = []
    for _, g in _blocks(df):
        g = g.reset_index(drop=True)
        dr = g["phase"] == "drive"
        if not dr.any():
            continue
        seg = _segments(dr)
        for _, s in g[dr].groupby(seg[dr]):
            if len(s) < 3:
                continue
            v = s["speed_mps"].to_numpy(float)
            p = s["power_in_w"].to_numpy(float)
            dt = s["dt_s"].to_numpy(float)[1:]          # interval internal segmen saja
            if np.any(dt <= 0):
                continue
            T = float(dt.sum())
            if T < min_seg_s or v.min() < min_speed:
                continue
            vm = (v[:-1] + v[1:]) / 2
            rows.append({
                "run_id": s["run_id"].iloc[0],
                "track_id": s["track_id"].iloc[0] if "track_id" in s else "unknown",
                "drivetrain_id": s["drivetrain_id"].iloc[0] if "drivetrain_id" in s else "unknown",
                "T": T,
                "E": float(((p[:-1] + p[1:]) / 2 * dt).sum()),
                "ke": float((v[-1] ** 2 - v[0] ** 2) / 2),
                "S1": float((vm * dt).sum()),
                "S3": float((vm ** 3 * dt).sum()),
                "P_mean": float(p.mean()),
            })
    return pd.DataFrame(rows, columns=["run_id", "track_id", "drivetrain_id", "T", "E", "ke", "S1", "S3",
                                       "P_mean"])


def _x(seg: pd.DataFrame, c0, c2) -> np.ndarray:
    return seg["ke"].to_numpy() + np.asarray(c0) * seg["S1"].to_numpy() + np.asarray(c2) * seg["S3"].to_numpy()


def _fit_burn_xy(x: np.ndarray, T: np.ndarray, E: np.ndarray) -> tuple[float, float]:
    h = HuberRegressor(fit_intercept=False, max_iter=500).fit(np.c_[x, T], E)
    return float(h.coef_[0]), float(h.coef_[1])


def _fit_coast(points: pd.DataFrame) -> tuple[float, float, bool]:
    h = HuberRegressor(max_iter=500).fit(points[["speed_mps"]].to_numpy(float) ** 2,
                                         -points["accel_mps2"].to_numpy(float))
    c0, c2 = float(h.intercept_), float(h.coef_[0])
    clipped = c0 < 0 or c2 < 0
    # Secara fisika keduanya >= 0. Nilai negatif = noise → clip (dicatat di fit_report).
    return max(c0, 0.0), max(c2, 0.0), clipped


def _seg_resistance(seg: pd.DataFrame, pooled: tuple[float, float], track_coast: dict, mode: str):
    if mode == "track":
        c0 = seg["track_id"].map(lambda t: track_coast.get(t, {}).get("c0", pooled[0])).to_numpy(float)
        c2 = seg["track_id"].map(lambda t: track_coast.get(t, {}).get("c2", pooled[1])).to_numpy(float)
        return c0, c2
    return np.full(len(seg), pooled[0]), np.full(len(seg), pooled[1])


def check_physical(c0: float, c2: float, alpha: float, beta: float) -> list[str]:
    """Daftar masalah fisik parameter (kosong = OK)."""
    bad = []
    for n, v in (("c0", c0), ("c2", c2), ("alpha", alpha), ("beta", beta)):
        if not np.isfinite(v):
            bad.append(f"{n} tidak finite")
    if bad:
        return bad
    if c0 < 0 or c2 < 0:
        bad.append("c0/c2 negatif")
    if c0 + c2 <= 0:
        bad.append("hambatan nol (c0 = c2 = 0) — coasting tak pernah melambat")
    if alpha <= 0:
        bad.append(f"alpha {alpha:.1f} <= 0")
    if beta < 0:
        bad.append(f"beta {beta:.1f} < 0")
    return bad


@dataclass
class PhysicsPowerModel:
    c0: float = float("nan")
    c2: float = float("nan")
    alpha: float = float("nan")          # M/η [kg]
    beta: float = float("nan")           # [W]
    drive_threshold: float = 0.0         # x [W/kg] di atas ini dianggap burn (prediksi per baris)
    burn_resistance: str = "track"       # hambatan yang dipakai saat fit burn: track | pooled
    track_coast: dict[str, dict[str, Any]] = field(default_factory=dict)
    drivetrain_burn: dict[str, dict[str, Any]] = field(default_factory=dict)
    burn_power_range_w: tuple[float, float] = (float("nan"), float("nan"))   # p5–p95 data latih
    accel_max_mps2: float = float("nan")  # p99 akselerasi saat burn (batas traksi/arus)
    n_coast_points: int = 0
    n_burn_segments: int = 0
    uncertainty: dict[str, Any] = field(default_factory=dict)
    fit_report: dict[str, Any] = field(default_factory=dict)

    # --- fitting ---
    def fit(self, df: pd.DataFrame, min_speed: float = 2.0, min_coast_seg_s: float = 4.0,
            burn_resistance: str = "track", n_boot: int = 0, seed: int = 0) -> "PhysicsPowerModel":
        if burn_resistance not in ("track", "pooled"):
            raise ValueError("burn_resistance harus 'track' atau 'pooled'")
        self.burn_resistance = burn_resistance
        pts = coast_points(df, min_speed, min_coast_seg_s)
        if len(pts) < 50:
            raise ValueError(f"Titik coast terlalu sedikit ({len(pts)}) untuk fit hambatan")
        self.c0, self.c2, clipped = _fit_coast(pts)
        self.n_coast_points = len(pts)
        rep: dict[str, Any] = {"coast_clipped_to_zero": clipped, "rejected_fits": [], "fallbacks": []}
        self.track_coast = {}
        for tid, g in pts.groupby("track_id"):
            if tid == "unknown" or len(g) < MIN_COAST_POINTS_PER_TRACK:
                rep["fallbacks"].append(f"coast {tid}: {len(g)} titik < {MIN_COAST_POINTS_PER_TRACK} → pooled")
                continue
            c0, c2, cl = _fit_coast(g)
            if c0 + c2 <= 0:
                rep["rejected_fits"].append(f"coast {tid}: hambatan nol")
                continue
            self.track_coast[str(tid)] = {"c0": c0, "c2": c2, "n_points": int(len(g)), "clipped": cl,
                                          "runs": sorted(g["run_id"].unique().tolist())}

        seg = burn_segments(df, min_speed)
        if len(seg) < MIN_BURN_SEGMENTS:
            raise ValueError(f"Segmen burn terlalu sedikit ({len(seg)})")
        pooled = (self.c0, self.c2)
        res_cmp = {}
        for mode in ("pooled", "track"):
            c0v, c2v = _seg_resistance(seg, pooled, self.track_coast, mode)
            a, b = _fit_burn_xy(_x(seg, c0v, c2v), seg["T"].to_numpy(), seg["E"].to_numpy())
            resid = seg["E"].to_numpy() - (a * _x(seg, c0v, c2v) + b * seg["T"].to_numpy())
            res_cmp[mode] = {"alpha": a, "beta": b,
                             "median_abs_rel_resid": float(np.median(np.abs(resid) / np.maximum(seg["E"], 1.0)))}
        rep["burn_resistance_comparison"] = res_cmp
        self.alpha, self.beta = res_cmp[burn_resistance]["alpha"], res_cmp[burn_resistance]["beta"]
        self.n_burn_segments = len(seg)
        bad = check_physical(self.c0, self.c2, self.alpha, self.beta)
        if bad:
            raise ValueError(f"Parameter fisika gabungan tidak fisik: {bad}")

        drv = df[(df["phase"] == "drive") & (df["speed_mps"] > min_speed)]
        self.burn_power_range_w = (float(drv["power_in_w"].quantile(0.05)),
                                   float(drv["power_in_w"].quantile(0.95)))
        self.accel_max_mps2 = float(drv["accel_mps2"].quantile(0.99))

        self.drivetrain_burn = {}
        c0v, c2v = _seg_resistance(seg, pooled, self.track_coast, burn_resistance)
        seg = seg.assign(x=_x(seg, c0v, c2v))
        for did, g in seg.groupby("drivetrain_id"):
            if did == "unknown" or len(g) < MIN_BURN_SEGMENTS_PER_DRIVETRAIN:
                rep["fallbacks"].append(f"burn {did}: {len(g)} segmen < {MIN_BURN_SEGMENTS_PER_DRIVETRAIN} → pooled")
                continue
            a, b = _fit_burn_xy(g["x"].to_numpy(), g["T"].to_numpy(), g["E"].to_numpy())
            bad = check_physical(self.c0, self.c2, a, b)
            if bad:
                rep["rejected_fits"].append(f"burn {did}: {bad}")
                continue
            dd = drv[drv["drivetrain_id"] == did]
            self.drivetrain_burn[str(did)] = {
                "alpha": a, "beta": b, "n_segments": int(len(g)),
                "runs": sorted(g["run_id"].unique().tolist()),
                "tracks": sorted(g["track_id"].unique().tolist()),
                "burn_power_range_w": [float(dd["power_in_w"].quantile(0.05)),
                                       float(dd["power_in_w"].quantile(0.95))],
                "accel_max_mps2": float(dd["accel_mps2"].quantile(0.99)),
            }
        self.fit_report = rep

        # Ambang burn/coast untuk prediksi per baris: dipilih yang meminimalkan MAE di data latih.
        mv = df[df["phase"] != "stop"]
        v, a, p = mv["speed_mps"].to_numpy(), mv["accel_mps2"].to_numpy(), mv["power_in_w"].to_numpy()
        best = (np.inf, 0.0)
        for thr in np.linspace(0.0, 3.0, 31):
            self.drive_threshold = float(thr)
            mae = float(np.mean(np.abs(self.predict_power(v, a) - p)))
            best = min(best, (mae, float(thr)))
        self.drive_threshold = best[1]

        if n_boot > 0:
            self.uncertainty = self._bootstrap(pts, seg, n_boot, seed)
        return self

    def _bootstrap(self, pts: pd.DataFrame, seg: pd.DataFrame, n_boot: int, seed: int) -> dict[str, Any]:
        """Bootstrap per RUN: resample run dengan pengembalian, fit ulang coast (gabungan & per lintasan)
        dan burn (gabungan & per drivetrain). Return p5/p50/p95 + std."""
        rng = np.random.default_rng(seed)
        runs = sorted(set(pts["run_id"]) | set(seg["run_id"]))
        pts_by = {r: g for r, g in pts.groupby("run_id")}
        seg_by = {r: g for r, g in seg.groupby("run_id")}
        samples: dict[str, list[float]] = {}

        def add(k, v):
            samples.setdefault(k, []).append(v)

        for _ in range(n_boot):
            pick = rng.choice(runs, size=len(runs), replace=True)
            P = pd.concat([pts_by[r] for r in pick if r in pts_by], ignore_index=True)
            S = pd.concat([seg_by[r] for r in pick if r in seg_by], ignore_index=True)
            if len(P) < 50 or len(S) < MIN_BURN_SEGMENTS:
                continue
            c0, c2, _ = _fit_coast(P)
            add("c0", c0)
            add("c2", c2)
            tc = {}
            for tid in self.track_coast:
                g = P[P["track_id"] == tid]
                if len(g) >= MIN_COAST_POINTS_PER_TRACK:
                    tc[tid] = dict(zip(("c0", "c2"), _fit_coast(g)[:2]))
                    add(f"coast_{tid}_c0", tc[tid]["c0"])
                    add(f"coast_{tid}_c2", tc[tid]["c2"])
            c0v, c2v = _seg_resistance(S, (c0, c2), tc, self.burn_resistance)
            x = _x(S, c0v, c2v)
            a, b = _fit_burn_xy(x, S["T"].to_numpy(), S["E"].to_numpy())
            add("alpha", a)
            add("beta", b)
            for did in self.drivetrain_burn:
                m = (S["drivetrain_id"] == did).to_numpy()
                if m.sum() >= MIN_BURN_SEGMENTS_PER_DRIVETRAIN:
                    a, b = _fit_burn_xy(x[m], S["T"].to_numpy()[m], S["E"].to_numpy()[m])
                    add(f"burn_{did}_alpha", a)
                    add(f"burn_{did}_beta", b)
        out = {"method": "bootstrap per run", "n_boot": n_boot, "n_runs": len(runs), "params": {}}
        for k, v in samples.items():
            arr = np.asarray(v)
            out["params"][k] = {"n": int(len(arr)), "std": float(arr.std(ddof=1)) if len(arr) > 1 else None,
                                "p5": float(np.percentile(arr, 5)), "p50": float(np.percentile(arr, 50)),
                                "p95": float(np.percentile(arr, 95))}
        return out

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
        keys = cls.__dataclass_fields__.keys()
        d = {k: v for k, v in dict(d).items() if k in keys}
        d["burn_power_range_w"] = tuple(d.get("burn_power_range_w", (float("nan"), float("nan"))))
        for k in ("c0", "c2", "alpha", "beta", "accel_max_mps2"):     # JSON null → NaN
            if k in d and d[k] is None:
                d[k] = float("nan")
        return cls(**d)
