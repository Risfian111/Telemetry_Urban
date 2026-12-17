"""Optimasi strategi pulse-and-glide dengan GA di atas simulator berbasis model fisika.

Strategi = 3 angka yang bisa dipakai driver:
    v_low   : mulai gas (burn) saat kecepatan turun ke sini
    v_high  : lepas gas (coast) saat kecepatan naik ke sini
    P_burn  : daya baterai saat burn [W] (≈ arus × tegangan)
Batasan: kecepatan rata-rata >= min_avg_speed (dari rulebook — masih ASUMSI), v_high <= max_speed,
P_burn dalam rentang yang TERAMATI di data latih (tidak ekstrapolasi ke daya yang belum pernah dicoba).

Asumsi simulator (lihat README): lintasan datar, tanpa rem di tikungan, start dari diam sekali.
Hasilnya PREDIKSI MODEL — penghematan nyata harus dibuktikan dengan uji jalan.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.config import load_yaml, path
from src.models.physics import PhysicsPowerModel

log = logging.getLogger(__name__)
INFEASIBLE = 1e6


@dataclass
class SimResult:
    feasible: bool
    energy_wh: float
    time_s: float
    distance_m: float
    reason: str = ""

    @property
    def avg_speed(self) -> float:
        return self.distance_m / self.time_s if self.time_s > 0 else 0.0

    @property
    def wh_per_km(self) -> float:
        return self.energy_wh / (self.distance_m / 1000) if self.distance_m > 0 else float("inf")


class Simulator:
    def __init__(self, ph: PhysicsPowerModel, track: str | None, dt: float = 0.05):
        self.ph, self.track, self.dt = ph, track, dt
        self.c0, self.c2 = ph.coast_params(track)
        self.a_max = ph.accel_max_mps2

    def _r(self, v):
        return self.c0 + self.c2 * v * v

    def _burn(self, v0: float, v1: float, P: float):
        """Burn dari v0 ke v1 pada daya P. Return (E_J, t, d) atau None jika tak tercapai."""
        ph, dt = self.ph, self.dt
        v, t, d, E = v0, 0.0, 0.0, 0.0
        while v < v1:
            vv = max(v, 0.3)
            a = (P - ph.beta) / (ph.alpha * vv) - self._r(vv)
            p_used = P
            if a > self.a_max:                       # batas traksi/arus → daya yang dipakai lebih kecil
                a = self.a_max
                p_used = ph.alpha * (a + self._r(vv)) * vv + ph.beta
            if a < 1e-3:
                return None
            v_new = v + a * dt
            d += (v + v_new) / 2 * dt
            E += p_used * dt
            t += dt
            v = v_new
            if t > 3600:
                return None
        return E, t, d

    def _coast(self, v0: float, v1: float):
        """Coast dari v0 turun ke v1 (analitik untuk dv/dt = −(c0 + c2 v²))."""
        c0, c2 = self.c0, self.c2
        if c2 <= 0:
            t = (v0 - v1) / c0
            return t, (v0 * v0 - v1 * v1) / (2 * c0)
        k = np.sqrt(c0 * c2)
        t = (np.arctan(v0 * np.sqrt(c2 / c0)) - np.arctan(v1 * np.sqrt(c2 / c0))) / k
        d = np.log((c0 + c2 * v0 * v0) / (c0 + c2 * v1 * v1)) / (2 * c2)
        return float(t), float(d)

    def pulse_and_glide(self, v_low: float, v_high: float, P: float, distance_m: float) -> SimResult:
        if not (0 < v_low < v_high):
            return SimResult(False, INFEASIBLE, 1, distance_m, "v_low >= v_high")
        start = self._burn(0.0, v_high, P)
        cyc_b = self._burn(v_low, v_high, P)
        if start is None or cyc_b is None:
            return SimResult(False, INFEASIBLE, 1, distance_m, "daya burn tidak cukup mencapai v_high")
        tc, dc = self._coast(v_high, v_low)
        Eb, tb, db = cyc_b
        Es, ts, ds = start
        d_cycle, t_cycle = db + dc, tb + tc
        n = max(distance_m - ds, 0.0) / d_cycle
        E = Es + n * Eb
        T = ts + n * t_cycle
        return SimResult(True, E / 3600, T, distance_m)

    def constant_speed(self, v: float, P_start: float, distance_m: float) -> SimResult:
        """Baseline: akselerasi ke v lalu tahan kecepatan konstan (burn terus-menerus)."""
        start = self._burn(0.0, v, P_start)
        if start is None:
            return SimResult(False, INFEASIBLE, 1, distance_m, "tak tercapai")
        Es, ts, ds = start
        p_cruise = self.ph.alpha * self._r(v) * v + self.ph.beta
        rest = max(distance_m - ds, 0.0)
        return SimResult(True, (Es + p_cruise * rest / v) / 3600, ts + rest / v, distance_m)


# ---------------------------------------------------------------- GA
@dataclass
class Bounds:
    lo: np.ndarray
    hi: np.ndarray
    min_band: float

    def repair(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, self.lo, self.hi)
        if x[1] - x[0] < self.min_band:
            mid = (x[0] + x[1]) / 2
            x[0], x[1] = mid - self.min_band / 2, mid + self.min_band / 2
            x = np.clip(x, self.lo, self.hi)
            if x[1] - x[0] < self.min_band:          # mentok di batas → geser
                x[0] = x[1] - self.min_band
        return x


def objective(sim: Simulator, x: np.ndarray, distance_m: float, v_min_avg: float) -> tuple[float, SimResult]:
    r = sim.pulse_and_glide(x[0], x[1], x[2], distance_m)
    if not r.feasible:
        return INFEASIBLE, r
    pen = max(0.0, v_min_avg - r.avg_speed) * 100.0        # pelanggaran batas kecepatan rata-rata
    return r.wh_per_km + pen, r


def genetic_search(sim: Simulator, b: Bounds, distance_m: float, v_min_avg: float,
                   population: int, generations: int, mutation_rate: float, elite: int, seed: int):
    rng = np.random.default_rng(seed)
    pop = np.array([b.repair(rng.uniform(b.lo, b.hi)) for _ in range(population)])
    span = b.hi - b.lo
    history = []
    for gen in range(generations):
        fit = np.array([objective(sim, x, distance_m, v_min_avg)[0] for x in pop])
        order = np.argsort(fit)
        pop, fit = pop[order], fit[order]
        history.append(float(fit[0]))
        new = [pop[i].copy() for i in range(elite)]
        while len(new) < population:
            i, j = rng.integers(0, population, 2), rng.integers(0, population, 2)
            p1, p2 = pop[i.min()], pop[j.min()]              # tournament (pop terurut)
            w = rng.uniform(-0.25, 1.25, size=3)              # blend crossover (BLX)
            child = p1 + w * (p2 - p1)
            mut = rng.random(3) < mutation_rate
            child = child + mut * rng.normal(0, 0.1, 3) * span
            new.append(b.repair(child))
        pop = np.array(new)
    fit = np.array([objective(sim, x, distance_m, v_min_avg)[0] for x in pop])
    best = pop[int(np.argmin(fit))]
    return best, history


def grid_search(sim: Simulator, b: Bounds, distance_m: float, v_min_avg: float, n: int = 16):
    """Pemeriksa independen untuk GA (brute force kasar)."""
    best, best_f = None, np.inf
    for vl in np.linspace(b.lo[0], b.hi[0], n):
        for vh in np.linspace(b.lo[1], b.hi[1], n):
            if vh - vl < b.min_band:
                continue
            for P in np.linspace(b.lo[2], b.hi[2], 8):
                f, _ = objective(sim, np.array([vl, vh, P]), distance_m, v_min_avg)
                if f < best_f:
                    best, best_f = np.array([vl, vh, P]), f
    return best, best_f


def load_physics(cfg: dict[str, Any]) -> PhysicsPowerModel:
    f = path(cfg, "artifacts_dir") / "physics.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} belum ada — jalankan `python main.py train` dulu")
    d = json.loads(f.read_text(encoding="utf-8"))
    keys = PhysicsPowerModel.__dataclass_fields__.keys()
    return PhysicsPowerModel.from_dict({k: v for k, v in d.items() if k in keys})


def _strategy_dict(x, r: SimResult, v_nominal: float, sim: "Simulator | None" = None) -> dict[str, Any]:
    cyc = {}
    if sim is not None:
        b = sim._burn(float(x[0]), float(x[1]), float(x[2]))
        tc, _ = sim._coast(float(x[1]), float(x[0]))
        if b is not None:
            cyc = {"burn_s_per_cycle": round(b[1], 1), "coast_s_per_cycle": round(tc, 1)}
    return cyc | {
        "v_low_mps": round(float(x[0]), 3), "v_low_kmh": round(float(x[0]) * 3.6, 1),
        "v_high_mps": round(float(x[1]), 3), "v_high_kmh": round(float(x[1]) * 3.6, 1),
        "burn_power_w": round(float(x[2]), 1),
        "burn_current_a_at_nominal_v": round(float(x[2]) / v_nominal, 2),
        "pred_wh_per_km": round(r.wh_per_km, 3), "pred_avg_speed_mps": round(r.avg_speed, 3),
        "pred_energy_wh": round(r.energy_wh, 2), "pred_time_s": round(r.time_s, 1),
    }


def optimize(ph: PhysicsPowerModel, track_cfg: dict[str, Any], v_min_avg: float | None = None,
             nominal_voltage: float = 58.5) -> dict[str, Any]:
    t, race, sb, ga = track_cfg["track"], track_cfg["race"], track_cfg["strategy_bounds"], track_cfg["ga"]
    distance = t["lap_length_m"] * t["laps"]
    v_min_avg = race["min_avg_speed_mps"] if v_min_avg is None else v_min_avg
    dt_id = t.get("drivetrain")
    ph = ph.for_drivetrain(dt_id)
    sim = Simulator(ph, t.get("physics_track"))
    p_lo, p_hi = sb["burn_power_w"] or ph.burn_power_range_w
    vh_hi = min(sb["v_high_mps"][1], race["max_speed_mps"])
    b = Bounds(np.array([sb["v_low_mps"][0], sb["v_high_mps"][0], p_lo]),
               np.array([sb["v_low_mps"][1], vh_hi, p_hi]), sb["min_band_mps"])

    best, hist = genetic_search(sim, b, distance, v_min_avg, ga["population"], ga["generations"],
                                ga["mutation_rate"], ga["elite"], ga["seed"])
    f_best, r_best = objective(sim, best, distance, v_min_avg)
    g_best, g_f = grid_search(sim, b, distance, v_min_avg)
    base = sim.constant_speed(v_min_avg * 1.01, p_hi, distance)

    return {
        "track": t, "physics_track_used": t.get("physics_track") if t.get("physics_track") in ph.track_coast else "pooled",
        "drivetrain_used": dt_id if dt_id in ph.drivetrain_burn else "pooled",
        "coast_params": {"c0": sim.c0, "c2": sim.c2},
        "burn_params": {"alpha": ph.alpha, "beta": ph.beta},
        "min_avg_speed_mps": v_min_avg, "distance_m": distance,
        "bounds": {"lo": b.lo.tolist(), "hi": b.hi.tolist()},
        "best": _strategy_dict(best, r_best, nominal_voltage, sim) | {"constraint_ok": bool(r_best.avg_speed >= v_min_avg - 1e-6)},
        "grid_check": {"wh_per_km": round(float(g_f), 3), "params": [round(float(v), 3) for v in g_best],
                       "ga_minus_grid_wh_per_km": round(float(f_best - g_f), 4)},
        "grid_check_note": "GA harus <= grid (grid kasar); nilai negatif = GA lebih baik",
        "baseline_constant_speed": {"speed_mps": round(v_min_avg * 1.01, 3),
                                    "pred_wh_per_km": round(base.wh_per_km, 3)},
        "ga_history": hist,
        "_sim": sim, "_bounds": b,
    }


def run_optimize(cfg: dict[str, Any]) -> dict[str, Any]:
    ph = load_physics(cfg)
    tc = load_yaml("track.yaml")
    res = optimize(ph, tc)
    sim, b = res.pop("_sim"), res.pop("_bounds")
    distance = res["distance_m"]

    # Sensitivitas: Wh/km optimum vs syarat kecepatan rata-rata (berguna saat rulebook keluar).
    sens = []
    for v in np.round(np.arange(5.0, 8.51, 0.5), 2):
        x, _ = grid_search(sim, b, distance, float(v), n=12)
        if x is None:
            continue
        f, r = objective(sim, x, distance, float(v))
        if f < INFEASIBLE and r.avg_speed >= v - 1e-6:
            sens.append({"min_avg_speed_mps": float(v), "min_avg_speed_kmh": round(float(v) * 3.6, 1),
                         "pred_wh_per_km": round(r.wh_per_km, 3),
                         "v_low_kmh": round(x[0] * 3.6, 1), "v_high_kmh": round(x[1] * 3.6, 1),
                         "burn_power_w": round(float(x[2]), 0)})
    res["sensitivity_min_avg_speed"] = sens

    # Pembanding dunia nyata: Wh/km terukur terbaik di lintasan yang sama (bukan prediksi).
    rep_file = path(cfg, "reports_dir") / "ingest_report.csv"
    if rep_file.exists():
        import pandas as pd
        rep = pd.read_csv(rep_file)
        same = rep[(rep.status == "ok") & (rep.track_id == tc["track"].get("physics_track"))]
        if "drivetrain_id" in rep and tc["track"].get("drivetrain"):
            same_dt = same[same.drivetrain_id == tc["track"]["drivetrain"]]
            same = same_dt if len(same_dt) else same
        if len(same):
            r = same.sort_values("wh_per_km").iloc[0]
            res["best_real_run_same_track"] = {"run_id": r.run_id, "drivetrain_id": r.get("drivetrain_id"), "wh_per_km_measured": round(r.wh_per_km, 3),
                                               "avg_moving_speed_mps": round(r.avg_moving_speed_mps, 3)}

    res["status"] = ("PREDIKSI MODEL — belum diverifikasi di kendaraan. Parameter lomba masih ASUMSI"
                     if not tc.get("status", {}).get("verified") else "parameter lomba terverifikasi")
    res["summary"] = {k: res[k] for k in ("status", "physics_track_used", "drivetrain_used", "burn_params",
                                          "min_avg_speed_mps", "best",
                                          "grid_check", "baseline_constant_speed")} | {
        "best_real_run_same_track": res.get("best_real_run_same_track"),
        "sensitivity_min_avg_speed": sens}
    out = path(cfg, "reports_dir") / "strategy.json"
    out.write_text(json.dumps({k: v for k, v in res.items() if k != "summary"}, indent=2, default=float),
                   encoding="utf-8")
    _plot(res, path(cfg, "reports_dir") / "figures" / "strategy.png")
    return res


def _plot(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(res["ga_history"], color="#2a6fdb")
    ax[0].set_xlabel("generasi")
    ax[0].set_ylabel("Wh/km (+penalti)")
    ax[0].set_title("Konvergensi GA")
    s = res["sensitivity_min_avg_speed"]
    if s:
        ax[1].plot([x["min_avg_speed_kmh"] for x in s], [x["pred_wh_per_km"] for x in s], "o-", color="#d9534f")
    ax[1].set_xlabel("syarat kecepatan rata-rata (km/h)")
    ax[1].set_ylabel("Wh/km optimum (prediksi)")
    ax[1].set_title("Biaya energi vs syarat kecepatan")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
