"""Optimasi strategi pulse-and-glide (GA + grid) di atas simulator fisika, dengan constraint eksplisit.

Strategi = 3 angka yang DITERIMA driver (setelah pembulatan tampilan):
    v_low  [km/h] : mulai gas saat kecepatan turun ke sini
    v_high [km/h] : lepas gas saat kecepatan naik ke sini
    I_burn [A]    : arus baterai target saat gas (daya = I × tegangan nominal)

Pemisahan status (lihat strategy.json → status_detail):
    physics_feasible   : simulator mencapai ambang & garis finis
    race_constraints_ok: semua constraint yang BERLAKU terpenuhi (waktu, kecepatan maks, band, daya, arus)
    rules_verified     : parameter lomba dari rulebook terverifikasi manusia (saat ini false)
    vehicle_validated  : strategi sudah diuji di kendaraan (selalu false sampai uji A/B — docs/VALIDATION.md)

Nilai objektif (dengan penalti) hanya untuk pencarian; TIDAK pernah dilaporkan sebagai Wh/km.
Jika tak ada kandidat layak → status INFEASIBLE, best = null, active = false (strategi lama tak dipakai).
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.config import load_yaml, path
from src.io_utils import atomic_write_json, sha256_file, sha256_obj
from src.models.physics import PhysicsPowerModel
from src.optimization.race import ConfigError, RaceSpec, build_race_spec
from src.optimization.simulator import PhysicsError, SimResult, Simulator

log = logging.getLogger(__name__)

SCHEMA_VERSION = "2"
STATUS_OK, STATUS_INFEASIBLE, STATUS_BLOCKED, STATUS_ERROR = "OK", "INFEASIBLE", "BLOCKED", "CONFIG_ERROR"
PENALTY = 1e3
STRATEGY_FILE = "strategy.json"
LAST_VALID_FILE = "strategy_last_valid.json"
OK_STATES = ("ok", "not_configured", "not_evaluated", "waived")

__all__ = ["Bounds", "Evaluation", "Simulator", "SimResult", "evaluate", "objective", "genetic_search",
           "grid_search", "load_physics", "optimize", "run_optimize", "finalize_for_driver", "ConfigError"]


# ---------------------------------------------------------------- batas pencarian
@dataclass
class Bounds:
    lo: np.ndarray
    hi: np.ndarray
    min_band: float

    def __post_init__(self):
        self.lo, self.hi = np.asarray(self.lo, float), np.asarray(self.hi, float)
        if not (np.all(np.isfinite(self.lo)) and np.all(np.isfinite(self.hi)) and math.isfinite(self.min_band)):
            raise ConfigError("batas strategi harus finite")
        if np.any(self.lo > self.hi):
            raise ConfigError(f"batas bawah > batas atas: lo={self.lo.tolist()} hi={self.hi.tolist()}")
        if self.min_band <= 0:
            raise ConfigError("min_band_mps harus > 0")
        if self.lo[0] <= 0 or self.lo[2] <= 0:
            raise ConfigError("v_low dan daya burn minimum harus > 0")
        if self.hi[1] - self.lo[0] < self.min_band:
            raise ConfigError(f"Tidak ada irisan layak: v_high maks {self.hi[1]:.2f} − v_low min {self.lo[0]:.2f} "
                              f"< min_band {self.min_band:.2f} m/s")

    def repair(self, x: np.ndarray) -> np.ndarray:
        """Proyeksikan x ke dalam batas DAN v_high − v_low ≥ min_band (selalu berhasil setelah validasi)."""
        x = np.clip(np.asarray(x, float), self.lo, self.hi)
        if x[1] - x[0] < self.min_band:
            x[1] = min(x[0] + self.min_band, self.hi[1])
            x[0] = max(min(x[0], x[1] - self.min_band), self.lo[0])
            if x[1] - x[0] < self.min_band:
                x[1] = x[0] + self.min_band
        return x

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        return bool(np.all(x >= self.lo - tol) and np.all(x <= self.hi + tol) and x[1] - x[0] >= self.min_band - tol)


@dataclass
class PowerSupport:
    data_range_w: tuple[float, float]
    search_range_w: tuple[float, float]
    extrapolation_allowed: bool


def make_bounds(spec: RaceSpec, sb: dict[str, Any], ph: PhysicsPowerModel) -> tuple[Bounds, PowerSupport, list[str]]:
    warn = []
    vl, vh = sb["v_low_mps"], sb["v_high_mps"]
    for name, r in (("v_low_mps", vl), ("v_high_mps", vh)):
        if not (isinstance(r, (list, tuple)) and len(r) == 2 and r[0] < r[1]):
            raise ConfigError(f"strategy_bounds.{name} harus [min, max] dengan min < max, dapat {r}")
    vh_hi = vh[1] if spec.max_speed_mps is None else min(vh[1], spec.max_speed_mps)
    data = tuple(float(p) for p in ph.burn_power_range_w)
    if not all(math.isfinite(p) for p in data) or data[0] >= data[1] or data[1] <= 0:
        raise ConfigError(f"rentang daya burn dari data tidak valid: {data}")
    allow = bool(sb.get("allow_power_extrapolation", False))
    if sb.get("burn_power_w"):
        p_lo, p_hi = (float(v) for v in sb["burn_power_w"])
        if not (0 < p_lo < p_hi):
            raise ConfigError(f"strategy_bounds.burn_power_w harus 0 < min < max, dapat {sb['burn_power_w']}")
        if not allow:
            if p_lo < data[0] or p_hi > data[1]:
                warn.append(f"burn_power_w {p_lo:.0f}–{p_hi:.0f} W dipotong ke rentang data "
                            f"{data[0]:.0f}–{data[1]:.0f} W (anti-ekstrapolasi)")
            p_lo, p_hi = max(p_lo, data[0]), min(p_hi, data[1])
            if p_lo >= p_hi:
                raise ConfigError(f"burn_power_w tidak beririsan dengan rentang daya teramati {data}")
        else:
            warn.append("EKSTRAPOLASI daya burn diizinkan — di luar data latih, prediksi tidak didukung data")
    else:
        p_lo, p_hi = max(data[0], 1.0), data[1]
    if spec.max_battery_current_a is not None:
        v_use = spec.min_voltage_v or spec.nominal_voltage_v
        p_cap = spec.max_battery_current_a * v_use
        if p_cap < p_hi:
            warn.append(f"daya burn maks dibatasi {p_cap:.0f} W oleh arus baterai maks "
                        f"{spec.max_battery_current_a} A @ {v_use} V")
            p_hi = p_cap
        if p_lo >= p_hi:
            raise ConfigError(f"Batas arus baterai ({spec.max_battery_current_a} A) di bawah daya burn minimum "
                              f"yang didukung data ({p_lo:.0f} W)")
    b = Bounds(np.array([vl[0], vh[0], p_lo]), np.array([vl[1], vh_hi, p_hi]), float(sb["min_band_mps"]))
    return b, PowerSupport(data, (p_lo, p_hi), allow), warn


# ---------------------------------------------------------------- evaluasi
@dataclass
class Evaluation:
    x: tuple[float, float, float]
    sim: SimResult
    total_time_s: float | None
    finish_margin_s: float | None            # batas waktu − margin − waktu total (positif = lebih cepat)
    race_avg_speed_mps: float | None         # jarak / waktu total (termasuk overhead)
    constraints: dict[str, dict[str, Any]]
    constraint_ok: bool
    objective: float                          # HANYA untuk pencarian (berisi penalti)
    violations: list[str] = field(default_factory=list)

    @property
    def wh_per_km(self) -> float | None:
        return self.sim.wh_per_km

    def summary(self) -> dict[str, Any]:
        s = self.sim
        return {
            "v_low_mps": self.x[0], "v_high_mps": self.x[1], "burn_power_w": self.x[2],
            "physics_feasible": s.feasible, "constraint_ok": self.constraint_ok,
            "pred_wh_per_km": s.wh_per_km, "pred_energy_wh": s.energy_wh,
            "pred_drive_time_s": s.drive_time_s, "pred_total_time_s": self.total_time_s,
            "finish_margin_s": self.finish_margin_s, "pred_race_avg_speed_mps": self.race_avg_speed_mps,
            "v_peak_mps": s.v_peak_mps, "v_trough_mps": s.v_trough_mps,
            "burn_s_per_cycle": s.burn_s_per_cycle, "coast_s_per_cycle": s.coast_s_per_cycle,
            "finish_phase": s.finish_phase, "constraints": self.constraints, "violations": self.violations,
            "sim_reason": s.reason or None,
        }


def evaluate(sim: Simulator, x, spec: RaceSpec, b: Bounds, support: PowerSupport) -> Evaluation:
    vl, vh, P = (float(v) for v in x)
    r = sim.pulse_and_glide(vl, vh, P, spec.distance_m)
    c: dict[str, dict[str, Any]] = {}
    viol: list[str] = []
    pen = 0.0

    def put(name, status, value=None, limit=None, note=None):
        c[name] = {"status": status, "value": value, "limit": limit} | ({"note": note} if note else {})
        if status == "violated":
            viol.append(name)

    put("physics", "ok" if r.feasible else "violated", r.reason_code or None)
    if not r.feasible:
        pen += PENALTY
    band = vh - vl
    put("min_band", "ok" if band >= b.min_band - 1e-9 else "violated", band, b.min_band)
    pen += max(0.0, b.min_band - band) * 100
    lo, hi = support.data_range_w
    if lo - 1e-6 <= P <= hi + 1e-6:
        put("power_data_support", "ok", P, [lo, hi])
    else:
        put("power_data_support", "waived" if support.extrapolation_allowed else "violated", P, [lo, hi])
        if not support.extrapolation_allowed:
            pen += min(abs(P - lo), abs(P - hi))
    v_use = spec.min_voltage_v or spec.nominal_voltage_v
    i_bat = P / v_use
    if spec.max_battery_current_a is None:
        put("battery_current", "not_configured", i_bat, None, f"P/V pada {v_use} V")
    else:
        ok = i_bat <= spec.max_battery_current_a + 1e-9
        put("battery_current", "ok" if ok else "violated", i_bat, spec.max_battery_current_a, f"P/V pada {v_use} V")
        pen += max(0.0, i_bat - spec.max_battery_current_a) * 10
    put("motor_current", "not_evaluated", None, spec.max_motor_current_a,
        "arus motor tidak dimodelkan simulator — butuh peta motor/torsi")

    total = margin = avg = None
    if r.feasible:
        total = r.drive_time_s + spec.overhead_s
        margin = spec.time_limit_s - spec.time_margin_s - total
        avg = spec.distance_m / total
        put("time_limit", "ok" if margin >= -1e-9 else "violated", total, spec.time_limit_s - spec.time_margin_s)
        pen += max(0.0, -margin) / 10.0
        if spec.max_speed_mps is None:
            put("max_speed", "not_configured", r.v_peak_mps, None)
        else:
            ok = r.v_peak_mps <= spec.max_speed_mps + 1e-9
            put("max_speed", "ok" if ok else "violated", r.v_peak_mps, spec.max_speed_mps)
            pen += max(0.0, r.v_peak_mps - spec.max_speed_mps) * 10
    else:
        put("time_limit", "not_evaluated", None, spec.time_limit_s - spec.time_margin_s, "simulasi gagal")
        put("max_speed", "not_evaluated", None, spec.max_speed_mps, "simulasi gagal")

    numbers_ok = r.feasible and all(v is not None and math.isfinite(v)
                                    for v in (r.energy_wh, r.drive_time_s, r.wh_per_km))
    ok = numbers_ok and all(v["status"] in OK_STATES for v in c.values())
    obj = float(r.wh_per_km) if ok else PENALTY + pen + (0.0 if r.wh_per_km is None else float(r.wh_per_km))
    return Evaluation((vl, vh, P), r, total, margin, avg, c, ok, obj, viol)


def objective(sim: Simulator, x, spec: RaceSpec, b: Bounds, support: PowerSupport) -> tuple[float, Evaluation]:
    e = evaluate(sim, x, spec, b, support)
    return e.objective, e


def _better(a: Evaluation | None, b: Evaluation | None) -> Evaluation | None:
    """Kandidat LAYAK dengan Wh/km terkecil (None bila keduanya tidak layak)."""
    cands = [e for e in (a, b) if e is not None and e.constraint_ok]
    return min(cands, key=lambda e: e.sim.wh_per_km) if cands else None


# ---------------------------------------------------------------- pencarian
@dataclass
class SearchResult:
    best: Evaluation | None                  # kandidat layak terbaik (None = tidak ada)
    n_evaluated: int
    n_feasible: int
    history_objective: list[float] = field(default_factory=list)
    history_best_wh_per_km: list[float | None] = field(default_factory=list)
    violation_counts: dict[str, int] = field(default_factory=dict)


def genetic_search(sim: Simulator, b: Bounds, spec: RaceSpec, support: PowerSupport, population: int,
                   generations: int, mutation_rate: float, elite: int, seed: int) -> SearchResult:
    if population < 2 or generations < 1 or not (0 <= elite < population):
        raise ConfigError("parameter GA tidak valid (population >= 2, generations >= 1, 0 <= elite < population)")
    rng = np.random.default_rng(seed)
    pop = np.array([b.repair(rng.uniform(b.lo, b.hi)) for _ in range(population)])
    span = b.hi - b.lo
    res = SearchResult(None, 0, 0)

    def score(P):
        out = []
        for x in P:
            e = evaluate(sim, x, spec, b, support)
            res.n_evaluated += 1
            if e.constraint_ok:
                res.n_feasible += 1
            for v in e.violations:
                res.violation_counts[v] = res.violation_counts.get(v, 0) + 1
            res.best = _better(res.best, e)
            out.append(e.objective)
        return np.array(out)

    for _ in range(generations):
        fit = score(pop)
        order = np.argsort(fit, kind="stable")
        pop, fit = pop[order], fit[order]
        res.history_objective.append(float(fit[0]))
        res.history_best_wh_per_km.append(res.best.sim.wh_per_km if res.best else None)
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
    score(pop)
    return res


def grid_search(sim: Simulator, b: Bounds, spec: RaceSpec, support: PowerSupport, n: int = 16,
                n_power: int = 8) -> SearchResult:
    """Pemeriksa independen GA (brute force kasar) — hanya memeriksa PENCARIAN, bukan validitas model."""
    res = SearchResult(None, 0, 0)
    for vl in np.linspace(b.lo[0], b.hi[0], n):
        for vh in np.linspace(b.lo[1], b.hi[1], n):
            if vh - vl < b.min_band - 1e-9:
                continue
            for P in np.linspace(b.lo[2], b.hi[2], n_power):
                e = evaluate(sim, (vl, vh, P), spec, b, support)
                res.n_evaluated += 1
                if e.constraint_ok:
                    res.n_feasible += 1
                for v in e.violations:
                    res.violation_counts[v] = res.violation_counts.get(v, 0) + 1
                res.best = _better(res.best, e)
    return res


# ---------------------------------------------------------------- angka untuk driver
def _round_step(x: float, step: float, mode: str = "nearest") -> float:
    k = x / step
    k = math.floor(k + 1e-9) if mode == "floor" else math.ceil(k - 1e-9) if mode == "ceil" else round(k)
    return round(k * step, 6)


def to_display(x, disp: dict[str, Any], v_nom: float, mode: str = "nearest") -> dict[str, float]:
    return {"v_low_kmh": _round_step(x[0] * 3.6, disp["speed_step_kmh"], mode),
            "v_high_kmh": _round_step(x[1] * 3.6, disp["speed_step_kmh"], mode),
            "burn_current_a": _round_step(x[2] / v_nom, disp["current_step_a"], mode)}


def from_display(d: dict[str, float], v_nom: float) -> tuple[float, float, float]:
    return d["v_low_kmh"] / 3.6, d["v_high_kmh"] / 3.6, d["burn_current_a"] * v_nom


def finalize_for_driver(sim: Simulator, best: Evaluation, spec: RaceSpec, b: Bounds, support: PowerSupport,
                        disp: dict[str, Any], max_shift_steps: int = 8) -> tuple[Evaluation | None, dict, dict]:
    """Bulatkan ke presisi tampilan, SIMULASI ULANG angka yang diterima driver, koreksi bila gagal.

    Kandidat: kombinasi floor/ceil tiap angka + geser v_low/v_high naik ≤ max_shift_steps langkah +
    arus naik ≤ 5 langkah. Dipilih kandidat layak dengan Wh/km terkecil.
    """
    v_nom = spec.nominal_voltage_v
    s_v, s_i = disp["speed_step_kmh"], disp["current_step_a"]
    nearest = to_display(best.x, disp, v_nom)
    e_near = evaluate(sim, from_display(nearest, v_nom), spec, b, support)
    lo = to_display(best.x, disp, v_nom, "floor")
    cands, seen = [], set()
    for dl in range(0, max_shift_steps + 2):
        for dh in range(0, max_shift_steps + 2):
            for di in range(0, 7):
                d = {"v_low_kmh": round(lo["v_low_kmh"] + dl * s_v, 6),
                     "v_high_kmh": round(lo["v_high_kmh"] + dh * s_v, 6),
                     "burn_current_a": round(lo["burn_current_a"] + di * s_i, 6)}
                key = tuple(d.values())
                if key not in seen:
                    seen.add(key)
                    cands.append(d)
    best_e, best_d = (e_near, nearest) if e_near.constraint_ok else (None, None)
    for d in cands:
        e = evaluate(sim, from_display(d, v_nom), spec, b, support)
        if e.constraint_ok and (best_e is None or e.sim.wh_per_km < best_e.sim.wh_per_km - 1e-12):
            best_e, best_d = e, d
    info = {"nearest_rounding": nearest, "nearest_rounding_ok": e_near.constraint_ok,
            "nearest_rounding_eval": e_near.summary(), "n_candidates_checked": len(cands) + 1,
            "corrected": best_d is not None and best_d != nearest}
    return best_e, best_d or {}, info


# ---------------------------------------------------------------- artefak
def load_physics(cfg: dict[str, Any]) -> tuple[PhysicsPowerModel, dict[str, Any]]:
    f = path(cfg, "artifacts_dir") / "physics.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} belum ada — jalankan `python main.py train` dulu")
    d = json.loads(f.read_text(encoding="utf-8"))
    meta = {"physics_sha256": sha256_file(f), "dataset_md5": d.get("dataset_md5"),
            "train_runs": d.get("train_runs", []), "synthetic": bool(d.get("synthetic", False))}
    return PhysicsPowerModel.from_dict(d), meta


def _sensitivity(ph: PhysicsPowerModel, spec: RaceSpec, track: str | None, dt: float, x, b: Bounds,
                 support: PowerSupport) -> list[dict[str, Any]]:
    """Strategi TERPILIH (angka tampilan) dievaluasi ulang pada asumsi yang digeser."""
    out = []

    def run(name, value, ph_=ph, spec_=spec, dt_=dt, x_=x):
        try:
            s = Simulator(ph_, track, dt=dt_, delay_s=spec_.delay_s)
            e = evaluate(s, x_, spec_, b, support)
            out.append({"factor": name, "value": value, "pred_wh_per_km": e.sim.wh_per_km,
                        "finish_margin_s": e.finish_margin_s, "constraint_ok": e.constraint_ok,
                        "violations": e.violations})
        except (PhysicsError, ConfigError) as err:
            out.append({"factor": name, "value": value, "error": str(err)})

    for d in (0.01, 0.02, 0.05, 0.1):
        run("dt_s", d, dt_=d)
    for f in (0.9, 1.1):
        run("burn_power_x", f, x_=(x[0], x[1], x[2] * f))
    for f in (0.8, 0.9, 1.1, 1.2):
        m = PhysicsPowerModel.from_dict(ph.to_dict())
        m.c0, m.c2 = m.c0 * f, m.c2 * f
        m.track_coast = {k: v | {"c0": v["c0"] * f, "c2": v["c2"] * f} for k, v in m.track_coast.items()}
        run("resistance_x", f, ph_=m)
    for f in (0.9, 1.1):
        m = PhysicsPowerModel.from_dict(ph.to_dict())
        m.alpha = m.alpha * f
        run("alpha_x", f, ph_=m)
    for dly in (0.0, 0.5, 1.0, 2.0):
        s2 = RaceSpec(**{**_spec_fields(spec), "gps_latency_s": 0.0, "driver_reaction_s": dly})
        run("driver_delay_s", dly, spec_=s2)
    for dv in (-0.25, 0.25):
        if spec.min_avg_speed_mps is None:
            break
        v = spec.min_avg_speed_mps + dv
        tl = min(spec.distance_m / v, spec.max_time_s or math.inf)
        s2 = RaceSpec(**{**_spec_fields(spec), "min_avg_speed_mps": v, "time_limit_s": tl})
        run("min_avg_speed_mps", v, spec_=s2)
    # Panjang lintasan (ASUMSI) menentukan di fase mana garis finis jatuh → Wh/km bergerigi ±~1%.
    # Batas waktu ikut diskalakan (kecepatan rata-rata yang disyaratkan tetap).
    for f in (0.99, 1.01):
        s2 = RaceSpec(**{**_spec_fields(spec), "lap_length_m": spec.lap_length_m * f,
                         "distance_m": spec.distance_m * f,
                         "time_limit_s": spec.overhead_s + spec.time_margin_s + spec.drive_time_budget_s * f})
        run("distance_x", f, spec_=s2)
    return out


def _spec_fields(spec: RaceSpec) -> dict[str, Any]:
    return {k: getattr(spec, k) for k in spec.__dataclass_fields__}


def _sweep_min_avg_speed(sim: Simulator, spec: RaceSpec, b: Bounds, support: PowerSupport) -> list[dict[str, Any]]:
    """Wh/km optimum (grid kasar) vs syarat kecepatan rata-rata — berguna saat rulebook keluar."""
    out = []
    for v in np.round(np.arange(5.0, 8.51, 0.5), 2):
        tl = spec.distance_m / float(v)
        s2 = RaceSpec(**{**_spec_fields(spec), "min_avg_speed_mps": float(v), "time_limit_s": tl,
                         "max_time_s": None})
        if s2.drive_time_budget_s <= 0:
            continue
        g = grid_search(sim, b, s2, support, n=10, n_power=5)
        row = {"min_avg_speed_mps": float(v), "min_avg_speed_kmh": round(float(v) * 3.6, 1),
               "feasible": g.best is not None}
        if g.best:
            row |= {"pred_wh_per_km": g.best.sim.wh_per_km, "v_low_kmh": g.best.x[0] * 3.6,
                    "v_high_kmh": g.best.x[1] * 3.6, "burn_power_w": g.best.x[2]}
        out.append(row)
    return out


def _best_real_run(cfg, track: str | None, drivetrain: str | None) -> dict[str, Any] | None:
    rep_file = path(cfg, "reports_dir") / "ingest_report.csv"
    if not rep_file.exists():
        return None
    import pandas as pd
    rep = pd.read_csv(rep_file)
    if "comparable" not in rep:
        return None
    same = rep[(rep.status == "ok") & rep.comparable.astype(bool) & (rep.track_id == track)]
    if drivetrain:
        same = same[same.drivetrain_id == drivetrain]
    if same.empty:
        return None
    r = same.sort_values("wh_per_km").iloc[0]
    split = r.get("split", "")
    return {"run_id": r.run_id, "drivetrain_id": r.drivetrain_id, "split": split,
            "wh_per_km_measured": float(r.wh_per_km), "distance_m": float(r.distance_m),
            "avg_moving_speed_mps": float(r.avg_moving_speed_mps), "coverage": float(r.coverage),
            "n_comparable_runs_same_config": int(len(same)),
            "note": ("PENGUKURAN (data asli). Bukan uji A/B: kecepatan rata-rata/jarak berbeda dari skenario "
                     "simulasi" + ("; run ini dipakai TRAINING model, jadi bukan bukti independen"
                                   if split == "train" else ""))}


def optimize(ph: PhysicsPowerModel, track_cfg: dict[str, Any], rules_cfg: dict[str, Any] | None = None,
             phys_meta: dict[str, Any] | None = None, with_sensitivity: bool = True) -> dict[str, Any]:
    """Jalankan optimasi penuh. Return dict siap-JSON (lihat docs/INTEGRATION.md untuk skema)."""
    t = track_cfg["track"]
    sb, ga, disp = track_cfg["strategy_bounds"], track_cfg["ga"], track_cfg["display"]
    grid_cfg = track_cfg.get("grid", {"n_speed": 16, "n_power": 8})
    dt = float(track_cfg.get("simulation", {}).get("dt_s", 0.05))
    phys_meta = phys_meta or {}
    spec = build_race_spec(track_cfg, rules_cfg)
    dt_id, tr = t.get("drivetrain"), t.get("physics_track")
    fallbacks = []
    if dt_id not in ph.drivetrain_burn:
        fallbacks.append(f"drivetrain '{dt_id}' tidak terwakili cukup data → α, β GABUNGAN (pooled)")
    if tr not in ph.track_coast:
        fallbacks.append(f"lintasan '{tr}' tidak terwakili cukup data → hambatan GABUNGAN (pooled)")
    ph_d = ph.for_drivetrain(dt_id)
    sim = Simulator(ph_d, tr, dt=dt, delay_s=spec.delay_s)
    b, support, warnings = make_bounds(spec, sb, ph_d)
    warnings += [f"FALLBACK: {f}" for f in fallbacks]

    ga_res = genetic_search(sim, b, spec, support, ga["population"], ga["generations"], ga["mutation_rate"],
                            ga["elite"], ga["seed"])
    grid_res = grid_search(sim, b, spec, support, grid_cfg["n_speed"], grid_cfg["n_power"])
    internal = _better(ga_res.best, grid_res.best)
    source = None if internal is None else ("ga" if internal is ga_res.best else "grid")

    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic": bool(phys_meta.get("synthetic", False)),
        "track": {"physics_track": tr, "drivetrain": dt_id, "lap_length_m": spec.lap_length_m, "laps": spec.laps},
        "model_basis": {"coast": tr if tr in ph.track_coast else "pooled",
                        "burn": dt_id if dt_id in ph.drivetrain_burn else "pooled"},
        "fallbacks": fallbacks, "warnings": warnings,
        "race_spec": spec.to_dict(),
        "coast_params": {"c0": sim.c0, "c2": sim.c2},
        "burn_params": {"alpha": sim.alpha, "beta": sim.beta, "accel_max_mps2": sim.a_max},
        "bounds": {"lo": b.lo.tolist(), "hi": b.hi.tolist(), "min_band_mps": b.min_band,
                   "power_data_range_w": list(support.data_range_w)},
        "display_precision": disp,
        "provenance": {k: phys_meta.get(k) for k in ("physics_sha256", "dataset_md5", "train_runs")}
                      | {"config_sha256": sha256_obj({"track": track_cfg, "rules": rules_cfg})},
        "search": {
            "ga": {"n_evaluated": ga_res.n_evaluated, "n_feasible": ga_res.n_feasible,
                   "best": ga_res.best.summary() if ga_res.best else None,
                   "violation_counts": ga_res.violation_counts,
                   "history_objective_note": "objektif berisi PENALTI — bukan Wh/km",
                   "history_objective": ga_res.history_objective,
                   "history_best_feasible_wh_per_km": ga_res.history_best_wh_per_km},
            "grid": {"n_evaluated": grid_res.n_evaluated, "n_feasible": grid_res.n_feasible,
                     "best": grid_res.best.summary() if grid_res.best else None,
                     "violation_counts": grid_res.violation_counts},
            "selected_from": source,
            "selection_rule": "kandidat LAYAK (constraint_ok) dengan Wh/km terkecil dari GA ∪ grid",
            "ga_minus_grid_wh_per_km": (ga_res.best.sim.wh_per_km - grid_res.best.sim.wh_per_km
                                        if ga_res.best and grid_res.best else None),
        },
        "internal_optimum": internal.summary() if internal else None,
        "rules_verified": spec.rules_verified, "track_verified": spec.track_verified,
    }

    best_e = display = rounding = None
    if internal is not None:
        best_e, display, rounding = finalize_for_driver(sim, internal, spec, b, support, disp)
    out["rounding"] = rounding

    if best_e is None:
        n_eval = ga_res.n_evaluated + grid_res.n_evaluated
        viol = {k: ga_res.violation_counts.get(k, 0) + grid_res.violation_counts.get(k, 0)
                for k in set(ga_res.violation_counts) | set(grid_res.violation_counts)}
        out |= {"status": STATUS_INFEASIBLE, "active": False, "best": None, "constraint_ok": False,
                "infeasible": {"reason": ("tidak ada kandidat yang memenuhi semua constraint"
                                          if internal is None else
                                          "optimum internal layak, tetapi tidak ada angka tampilan yang layak"),
                               "n_evaluated": n_eval, "violation_counts": viol}}
    else:
        s = best_e.summary()
        best = display | {
            "v_low_mps": best_e.x[0], "v_high_mps": best_e.x[1], "burn_power_w": best_e.x[2],
            "burn_current_a_at_nominal_v": display["burn_current_a"], "nominal_voltage_v": spec.nominal_voltage_v,
        } | {k: s[k] for k in ("pred_wh_per_km", "pred_energy_wh", "pred_drive_time_s", "pred_total_time_s",
                               "finish_margin_s", "pred_race_avg_speed_mps", "v_peak_mps", "v_trough_mps",
                               "burn_s_per_cycle", "coast_s_per_cycle", "constraint_ok", "constraints")}
        blocked = bool(fallbacks) and not sb.get("allow_pooled_fallback", False)
        out |= {"status": STATUS_BLOCKED if blocked else STATUS_OK, "active": not blocked, "best": best,
                "constraint_ok": True}
        if blocked:
            out["blocked_reason"] = ("strategi memakai parameter GABUNGAN (fallback) — set "
                                     "strategy_bounds.allow_pooled_fallback: true untuk mengizinkan secara eksplisit")
        out["baseline_constant_speed"] = constant_speed_baseline(sim, spec, b.hi[2])
        if with_sensitivity:
            out["sensitivity"] = _sensitivity(ph_d, spec, tr, dt, best_e.x, b, support)
            out["sensitivity_min_avg_speed"] = _sweep_min_avg_speed(sim, spec, b, support)

    out["status_detail"] = {
        "physics_feasible": bool(best_e is not None and best_e.sim.feasible),
        "race_constraints_ok": bool(best_e is not None and best_e.constraint_ok),
        "rules_verified": spec.rules_verified, "track_verified": spec.track_verified,
        "vehicle_validated": False,
        "basis": "PREDIKSI MODEL fisika (lintasan datar). Belum diverifikasi di kendaraan — lihat docs/VALIDATION.md",
    }
    out["strategy_id"] = None if out.get("best") is None else sha256_obj(
        {"best": {k: out["best"][k] for k in ("v_low_kmh", "v_high_kmh", "burn_current_a")},
         "prov": out["provenance"], "track": out["track"]})[:16]
    return out


def constant_speed_baseline(sim: Simulator, spec: RaceSpec, p_start: float) -> dict[str, Any]:
    """Pembanding: start pada daya p_start lalu kecepatan konstan TERENDAH yang masih memenuhi batas waktu
    (dicari dengan bisection — tidak ada cadangan waktu karangan)."""
    budget = spec.drive_time_budget_s
    lo = spec.distance_m / budget
    hi = spec.max_speed_mps or 3 * lo

    def t_of(v):
        r = sim.constant_speed(v, p_start, spec.distance_m)
        return r, (r.drive_time_s if r.feasible else math.inf)

    r_hi, t_hi = t_of(hi)
    if t_hi > budget:
        return {"feasible": False, "note": "kecepatan konstan tidak dapat memenuhi batas waktu (SIMULASI)"}
    for _ in range(60):
        mid = (lo + hi) / 2
        if t_of(mid)[1] <= budget:
            hi = mid
        else:
            lo = mid
    r, _ = t_of(hi)
    return {"feasible": True, "speed_mps": hi, "start_power_w": p_start, "pred_wh_per_km": r.wh_per_km,
            "pred_total_time_s": r.drive_time_s + spec.overhead_s,
            "finish_margin_s": spec.time_limit_s - spec.time_margin_s - (r.drive_time_s + spec.overhead_s),
            "cruise_power_w": sim.alpha * sim._r(hi) * hi + sim.beta,
            "note": ("SIMULASI pembanding (bukan pengukuran): jarak, batas waktu & model fisika sama. "
                     "Model daya burn (alpha*F*v + beta) dikalibrasi dari fase burn/akselerasi; "
                     "belum divalidasi pada kecepatan konstan — selisih vs pulse-and-glide bukan bukti lapangan.")}


def _error_doc(status: str, reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "status": status, "active": False, "best": None,
            "constraint_ok": False, "strategy_id": None,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "infeasible": {"reason": reason}} | (extra or {})


def run_optimize(cfg: dict[str, Any], track_cfg: dict[str, Any] | None = None,
                 rules_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Optimasi + tulis reports/strategy.json SECARA ATOMIK. Strategi lama TIDAK dipertahankan jika gagal."""
    rep_dir = path(cfg, "reports_dir")
    out_file = rep_dir / STRATEGY_FILE
    track_cfg = track_cfg if track_cfg is not None else load_yaml("track.yaml")
    rules_cfg = rules_cfg if rules_cfg is not None else load_yaml("competition_rules.yaml")
    try:
        ph, meta = load_physics(cfg)
        res = optimize(ph, track_cfg, rules_cfg, meta)
    except (ConfigError, PhysicsError, FileNotFoundError) as e:
        res = _error_doc(STATUS_ERROR, f"{type(e).__name__}: {e}")
        atomic_write_json(out_file, res)
        res["summary"] = {k: res[k] for k in ("status", "active", "best", "infeasible")}
        return res

    best_real = _best_real_run(cfg, track_cfg["track"].get("physics_track"), track_cfg["track"].get("drivetrain"))
    res["best_real_run_same_config"] = best_real
    atomic_write_json(out_file, res)

    # Round-trip: baca kembali JSON, simulasikan ulang angka yang diterima driver.
    if res["best"] is not None:
        rt = check_roundtrip(out_file, ph, track_cfg, rules_cfg)
        res["roundtrip_check"] = rt
        if not rt["ok"]:
            res = _error_doc(STATUS_INFEASIBLE, f"ROUNDTRIP_MISMATCH: {rt}")
        atomic_write_json(out_file, res)
    if res["status"] == STATUS_OK and res["active"]:
        atomic_write_json(rep_dir / LAST_VALID_FILE, res)
    _plot(res, rep_dir / "figures" / "strategy.png")
    res["summary"] = _summary(res)
    return res


def check_roundtrip(f: Path, ph: PhysicsPowerModel, track_cfg, rules_cfg) -> dict[str, Any]:
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    spec = build_race_spec(track_cfg, rules_cfg)
    t = track_cfg["track"]
    ph_d = ph.for_drivetrain(t.get("drivetrain"))
    sim = Simulator(ph_d, t.get("physics_track"), dt=float(track_cfg.get("simulation", {}).get("dt_s", 0.05)),
                    delay_s=spec.delay_s)
    b, support, _ = make_bounds(spec, track_cfg["strategy_bounds"], ph_d)
    best = d["best"]
    e = evaluate(sim, from_display(best, spec.nominal_voltage_v), spec, b, support)
    diff = None if e.sim.wh_per_km is None else abs(e.sim.wh_per_km - best["pred_wh_per_km"])
    return {"ok": bool(e.constraint_ok and diff is not None and diff < 1e-9),
            "constraint_ok": e.constraint_ok, "wh_per_km_abs_diff": diff,
            "finish_margin_s": e.finish_margin_s}


def _summary(res: dict[str, Any]) -> dict[str, Any]:
    keys = ("status", "active", "strategy_id", "synthetic", "model_basis", "fallbacks", "warnings", "best",
            "rounding", "baseline_constant_speed", "best_real_run_same_config", "status_detail", "infeasible",
            "roundtrip_check")
    s = {k: res.get(k) for k in keys if k in res}
    if res.get("best"):
        s["best"] = {k: res["best"][k] for k in ("v_low_kmh", "v_high_kmh", "burn_current_a", "pred_wh_per_km",
                                                 "pred_total_time_s", "finish_margin_s", "v_peak_mps",
                                                 "burn_s_per_cycle", "coast_s_per_cycle")}
    if res.get("rounding"):
        s["rounding"] = {k: res["rounding"][k] for k in ("nearest_rounding", "nearest_rounding_ok", "corrected")}
    if "search" in res:
        s["search"] = {k: res["search"][k] for k in ("selected_from", "ga_minus_grid_wh_per_km")}
        s["race_spec"] = {k: res["race_spec"][k] for k in ("distance_m", "time_limit_s", "time_limit_basis",
                                                           "drive_time_budget_s", "sources")}
    return s


def _plot(res, out):
    if "search" not in res:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    h = [v if v is not None else np.nan for v in res["search"]["ga"]["history_best_feasible_wh_per_km"]]
    ax[0].plot(h, color="#2a6fdb")
    ax[0].set_xlabel("generasi")
    ax[0].set_ylabel("Wh/km kandidat LAYAK terbaik")
    ax[0].set_title("Konvergensi GA (simulasi)")
    s = [x for x in res.get("sensitivity_min_avg_speed", []) if x.get("feasible")]
    if s:
        ax[1].plot([x["min_avg_speed_kmh"] for x in s], [x["pred_wh_per_km"] for x in s], "o-", color="#d9534f")
    ax[1].set_xlabel("syarat kecepatan rata-rata (km/h)")
    ax[1].set_ylabel("Wh/km optimum (prediksi)")
    ax[1].set_title("Biaya energi vs syarat kecepatan (SIMULASI)")
    if res.get("synthetic"):
        fig.suptitle("SYNTHETIC — bukan data kendaraan", color="#c00")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
