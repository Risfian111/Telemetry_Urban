"""Simulator, constraint lomba, GA/grid, pembulatan angka driver, output atomik.

Parameter fisika acuan = physics.json commit f44eac0 (conftest.REF_PHYSICS), skenario datar 10 km, 6.5 m/s.
"""
import copy
import json
import math

import numpy as np
import pytest

from src.models.physics import PhysicsPowerModel
from src.optimization.race import ConfigError, build_race_spec
from src.optimization.simulator import PhysicsError, Simulator
from src.optimization.strategy import (PENALTY, Bounds, evaluate, finalize_for_driver, from_display,
                                       genetic_search, grid_search, make_bounds, optimize, run_optimize)
from src.synthetic import TRUE


def _true_physics():
    return PhysicsPowerModel(c0=TRUE["c0"], c2=TRUE["c2"], alpha=TRUE["alpha"], beta=TRUE["beta"],
                             burn_power_range_w=(300.0, 600.0), accel_max_mps2=1.0)


def _setup(ref_physics, track_cfg, rules_cfg):
    ph = ref_physics.for_drivetrain("ratio_3300")
    spec = build_race_spec(track_cfg, rules_cfg)
    sim = Simulator(ph, "pocan", dt=0.05, delay_s=spec.delay_s)
    b, sup, _ = make_bounds(spec, track_cfg["strategy_bounds"], ph)
    return ph, spec, sim, b, sup


# ------------------------------------------------------------------ simulator
def test_coast_analytic_matches_numeric():
    sim = Simulator(_true_physics(), None)
    t, d = sim.coast_time(8.0, 5.0), sim.coast_distance(8.0, 5.0)
    v, tt, dd, dt = 8.0, 0.0, 0.0, 1e-3
    while v > 5.0:
        a = -(TRUE["c0"] + TRUE["c2"] * v * v)
        dd += v * dt
        v += a * dt
        tt += dt
    assert t == pytest.approx(tt, rel=1e-2) and d == pytest.approx(dd, rel=1e-2)


@pytest.mark.parametrize("c0,c2", [(0.06, 0.0), (0.0, 0.0004)])
def test_coast_formulas_with_zero_term(c0, c2):
    ph = _true_physics()
    ph.c0, ph.c2 = c0, c2
    sim = Simulator(ph, None)
    v, tt, dd, dt = 8.0, 0.0, 0.0, 1e-4
    while v > 5.0:
        dd += v * dt
        v -= (c0 + c2 * v * v) * dt
        tt += dt
    assert sim.coast_time(8.0, 5.0) == pytest.approx(tt, rel=1e-3)
    assert sim.coast_distance(8.0, 5.0) == pytest.approx(dd, rel=1e-3)
    r = sim.pulse_and_glide(5.0, 7.0, 500, 3000)
    assert r.feasible and r.wh_per_km > 0


def test_unphysical_parameters_rejected():
    ph = _true_physics()
    ph.c0 = ph.c2 = 0.0
    with pytest.raises(PhysicsError):
        Simulator(ph, None)
    ph = _true_physics()
    ph.alpha = -5
    with pytest.raises(PhysicsError):
        Simulator(ph, None)
    with pytest.raises(PhysicsError):
        Simulator(_true_physics(), None, dt=0)


def test_burn_infeasible_low_power_has_no_physical_numbers():
    sim = Simulator(_true_physics(), None)
    r = sim.pulse_and_glide(6.0, 8.0, TRUE["beta"] + 10, 5000)
    assert not r.feasible and r.reason_code == "NO_REACH"
    assert r.energy_wh is None and r.drive_time_s is None and r.wh_per_km is None


def test_pulse_glide_beats_constant_speed_with_fixed_loss():
    sim = Simulator(_true_physics(), None)
    pg = sim.pulse_and_glide(5.5, 7.5, 600, 10_000)
    cs = sim.constant_speed(pg.avg_drive_speed_mps, 600, 10_000)
    assert pg.feasible and cs.feasible
    assert pg.wh_per_km < cs.wh_per_km


def test_finish_line_physical_and_monotone():
    """Energi & waktu naik monoton terhadap jarak; finis bisa terjadi di start, burn, atau coast."""
    sim = Simulator(_true_physics(), None)
    phases, last = set(), (0.0, 0.0)
    for D in np.linspace(5, 1500, 160):
        r = sim.pulse_and_glide(5.5, 7.5, 500, float(D))
        assert r.feasible
        assert r.energy_wh >= last[0] - 1e-12 and r.drive_time_s > last[1]
        last = (r.energy_wh, r.drive_time_s)
        phases.add(r.finish_phase)
    assert phases == {"start_burn", "cycle"}
    # finis di tengah coast: jarak start + sebagian coast → energi = energi start saja
    start = sim.pulse_and_glide(5.5, 7.5, 500, 1e9)
    d_start = sim.pulse_and_glide(5.5, 7.5, 500, 50).drive_time_s
    assert d_start > 0 and start.cycle_distance_m > 0


def test_very_short_track_finishes_during_start():
    sim = Simulator(_true_physics(), None)
    r = sim.pulse_and_glide(5.5, 7.5, 500, 20.0)
    assert r.feasible and r.finish_phase == "start_burn"
    assert r.v_peak_mps < 7.5                                      # tidak sempat mencapai v_high
    assert r.wh_per_km is not None and math.isfinite(r.wh_per_km)
    bad = sim.pulse_and_glide(5.5, 7.5, 500, 0.0)
    assert not bad.feasible and bad.reason_code == "INVALID_INPUT"


def test_driver_delay_overshoots_band():
    ph = _true_physics()
    r0 = Simulator(ph, None, delay_s=0.0).pulse_and_glide(5.5, 7.5, 500, 5000)
    r1 = Simulator(ph, None, delay_s=1.0).pulse_and_glide(5.5, 7.5, 500, 5000)
    assert r1.v_peak_mps > r0.v_peak_mps and r1.v_trough_mps < r0.v_trough_mps


# ------------------------------------------------------------------ konfigurasi lomba
def test_race_spec_sources_and_conflict(track_cfg, rules_cfg):
    spec = build_race_spec(track_cfg, rules_cfg)
    assert spec.distance_m == 10_000 and spec.time_limit_s == pytest.approx(10_000 / 6.5)
    assert spec.sources["min_avg_speed_mps"] == "track.yaml"
    rules_cfg["competition"]["track_length_m"] = 1200.0               # bertentangan dengan track.yaml (1000)
    with pytest.raises(ConfigError, match="Konflik"):
        build_race_spec(track_cfg, rules_cfg)
    rules_cfg["competition"]["track_length_m"] = 1000.0               # sama → OK, sumber keduanya dicatat
    assert "competition_rules.yaml" in build_race_spec(track_cfg, rules_cfg).sources["lap_length_m"]


@pytest.mark.parametrize("patch,match", [
    ({"race": {"min_avg_speed_mps": 12.0, "max_speed_mps": 11.0}}, "irisan"),
    ({"track": {"laps": 2.5}}, "bulat"),
    ({"track": {"lap_length_m": -1}}, "> 0"),
    ({"race": {"min_avg_speed_mps": None, "max_time_s": None}}, "batas waktu"),
    ({"scenario": {"time_margin_s": 5000.0}}, "Waktu tersisa"),
    ({"scenario": {"driver_reaction_s": -1}}, "negatif"),
])
def test_invalid_race_config_rejected(track_cfg, rules_cfg, patch, match):
    for k, v in patch.items():
        track_cfg[k] |= v
    with pytest.raises(ConfigError, match=match):
        build_race_spec(track_cfg, rules_cfg)


def test_incompatible_bounds_rejected():
    with pytest.raises(ConfigError, match="irisan"):
        Bounds(np.array([8.0, 5.0, 100.0]), np.array([9.0, 9.0, 600.0]), 1.5)
    with pytest.raises(ConfigError):
        Bounds(np.array([3.0, 5.0, 100.0]), np.array([2.0, 11.0, 600.0]), 1.5)


def test_bounds_repair_always_valid():
    b = Bounds(np.array([3.0, 5.0, 100.0]), np.array([9.0, 11.0, 600.0]), 1.5)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        x = b.repair(rng.normal(0, 20, 3))
        assert b.contains(x) and x[0] < x[1]


# ------------------------------------------------------------------ evaluasi & pencarian
def test_power_20_30_w_all_candidates_infeasible(ref_physics, track_cfg, rules_cfg):
    """Daya hanya 20–30 W dengan parameter acuan → tidak ada kandidat layak, tanpa metrik fisik palsu."""
    ph, spec, sim, _, sup = _setup(ref_physics, track_cfg, rules_cfg)
    b = Bounds(np.array([3.0, 5.0, 20.0]), np.array([9.0, 11.0, 30.0]), 1.5)
    ga = genetic_search(sim, b, spec, sup, population=12, generations=4, mutation_rate=0.25, elite=2, seed=0)
    gr = grid_search(sim, b, spec, sup, n=5, n_power=3)
    assert ga.best is None and gr.best is None and ga.n_feasible == gr.n_feasible == 0
    assert all(h >= PENALTY for h in ga.history_objective)
    assert all(h is None for h in ga.history_best_wh_per_km)
    e = evaluate(sim, (5.0, 7.0, 25.0), spec, b, sup)
    assert not e.constraint_ok and e.sim.wh_per_km is None and e.total_time_s is None
    assert e.constraints["physics"]["status"] == "violated"


def test_optimize_infeasible_returns_null_best(ref_physics, track_cfg, rules_cfg):
    track_cfg["strategy_bounds"] |= {"burn_power_w": [20.0, 30.0], "allow_power_extrapolation": True}
    track_cfg["ga"] |= {"population": 10, "generations": 3}
    track_cfg["grid"] = {"n_speed": 5, "n_power": 3}
    res = optimize(ref_physics, track_cfg, rules_cfg, {"physics_sha256": "x"})
    assert res["status"] == "INFEASIBLE" and res["best"] is None and res["active"] is False
    assert res["constraint_ok"] is False and res["strategy_id"] is None
    assert res["infeasible"]["violation_counts"]["physics"] > 0
    assert res["status_detail"]["physics_feasible"] is False


def test_time_limit_impossible_infeasible(ref_physics, track_cfg, rules_cfg):
    track_cfg["race"] |= {"min_avg_speed_mps": 10.8}                 # hampir = v maks 11 m/s
    track_cfg["ga"] |= {"population": 10, "generations": 3}
    track_cfg["grid"] = {"n_speed": 6, "n_power": 3}
    res = optimize(ref_physics, track_cfg, rules_cfg, {})
    assert res["status"] == "INFEASIBLE" and res["best"] is None
    assert res["infeasible"]["violation_counts"].get("time_limit", 0) > 0


def test_rounding_20_7_26_2_rejected_or_corrected(ref_physics, track_cfg, rules_cfg):
    """Optimum lama 5.756/7.286 m/s @ 662.39 W (p95 data) ditampilkan 20.7/26.2 km/h. Angka tampilan itu harus
    disimulasikan ulang; bila melanggar batas waktu, sistem wajib mengoreksi (tidak mempublikasikannya)."""
    ph, spec, sim, b, sup = _setup(ref_physics, track_cfg, rules_cfg)
    shown = evaluate(sim, (20.7 / 3.6, 26.2 / 3.6, 662.3896), spec, b, sup)
    internal = evaluate(sim, (5.756, 7.286, 662.3896), spec, b, sup)
    assert internal.constraint_ok and internal.finish_margin_s > 0
    assert not shown.constraint_ok and shown.constraints["time_limit"]["status"] == "violated"
    assert shown.finish_margin_s < 0                                   # meleset (lama: −1.46 s, kini ~−0.9 s)
    e, disp, info = finalize_for_driver(sim, internal, spec, b, sup, track_cfg["display"])
    assert e is not None and e.constraint_ok
    again = evaluate(sim, from_display(disp, spec.nominal_voltage_v), spec, b, sup)
    assert again.constraint_ok and again.sim.wh_per_km == e.sim.wh_per_km
    assert disp != {"v_low_kmh": 20.7, "v_high_kmh": 26.2, "burn_current_a": 11.3}


def test_ga_feasible_and_not_worse_than_grid():
    ph = _true_physics()
    tc = {"track": {"lap_length_m": 1000.0, "laps": 10}, "race": {"min_avg_speed_mps": 6.5, "max_speed_mps": 11.0},
          "vehicle": {"nominal_voltage_v": 58.5}}
    spec = build_race_spec(tc, {})
    sim = Simulator(ph, None)
    b = Bounds(np.array([3.0, 5.0, 300.0]), np.array([9.0, 11.0, 600.0]), 1.5)
    _, sup, _ = make_bounds(spec, {"v_low_mps": [3, 9], "v_high_mps": [5, 11], "min_band_mps": 1.5,
                                   "burn_power_w": None}, ph)
    ga = genetic_search(sim, b, spec, sup, population=30, generations=25, mutation_rate=0.25, elite=2, seed=1)
    gr = grid_search(sim, b, spec, sup, n=12, n_power=6)
    assert ga.best is not None and ga.best.constraint_ok and ga.best.finish_margin_s >= 0
    assert ga.best.x[1] - ga.best.x[0] >= 1.5 - 1e-9
    h = [v for v in ga.history_best_wh_per_km if v is not None]
    assert h == sorted(h, reverse=True)                                # arsip terbaik tidak memburuk
    assert ga.best.sim.wh_per_km <= gr.best.sim.wh_per_km + 0.05


def test_battery_current_limit_applied(ref_physics, track_cfg, rules_cfg):
    track_cfg["vehicle"] |= {"max_battery_current_a": 8.0}
    ph, spec, sim, b, sup = _setup(ref_physics, track_cfg, rules_cfg)
    assert b.hi[2] == pytest.approx(8.0 * 58.5)
    e = evaluate(sim, (5.7, 7.3, 600.0), spec, b, sup)
    assert e.constraints["battery_current"]["status"] == "violated" and not e.constraint_ok
    assert e.constraints["motor_current"]["status"] == "not_evaluated"


def test_pooled_fallback_blocks_activation(ref_physics, track_cfg, rules_cfg):
    track_cfg["track"]["drivetrain"] = "ratio_tidak_ada"
    track_cfg["ga"] |= {"population": 10, "generations": 3}
    track_cfg["grid"] = {"n_speed": 6, "n_power": 3}
    res = optimize(ref_physics, track_cfg, rules_cfg, {}, with_sensitivity=False)
    assert res["model_basis"]["burn"] == "pooled" and res["fallbacks"]
    assert res["status"] == "BLOCKED" and res["active"] is False


# ------------------------------------------------------------------ run_optimize: atomik & tanpa strategi basi
def _write_physics(cfg, tmp_path, physics_dict):
    art = tmp_path / "art"
    art.mkdir(exist_ok=True)
    (art / "physics.json").write_text(json.dumps(physics_dict), encoding="utf-8")
    cfg["paths"]["artifacts_dir"] = str(art)
    cfg["paths"]["reports_dir"] = str(tmp_path / "rep")


def test_run_optimize_ok_then_infeasible_never_keeps_old(cfg, tmp_path, track_cfg, rules_cfg):
    from tests.conftest import REF_PHYSICS
    _write_physics(cfg, tmp_path, REF_PHYSICS)
    small = copy.deepcopy(track_cfg)
    small["ga"] |= {"population": 16, "generations": 6}
    small["grid"] = {"n_speed": 8, "n_power": 4}
    ok = run_optimize(cfg, track_cfg=small, rules_cfg=rules_cfg)
    assert ok["status"] == "OK" and ok["roundtrip_check"]["ok"]
    f = tmp_path / "rep" / "strategy.json"
    d = json.loads(f.read_text(encoding="utf-8"))            # JSON ketat: tanpa NaN/Infinity
    assert d["best"]["constraint_ok"] and d["active"] and d["schema_version"] == "2"
    assert {"dt_s", "resistance_x", "driver_delay_s", "min_avg_speed_mps", "distance_x"} <= \
        {s["factor"] for s in d["sensitivity"]}
    last_valid = (tmp_path / "rep" / "strategy_last_valid.json").read_text(encoding="utf-8")

    bad = copy.deepcopy(small)
    bad["strategy_bounds"] |= {"burn_power_w": [20.0, 30.0], "allow_power_extrapolation": True}
    res = run_optimize(cfg, track_cfg=bad, rules_cfg=rules_cfg)
    d = json.loads(f.read_text(encoding="utf-8"))
    assert res["status"] == d["status"] == "INFEASIBLE" and d["best"] is None and d["active"] is False
    assert (tmp_path / "rep" / "strategy_last_valid.json").read_text(encoding="utf-8") == last_valid
    assert not list((tmp_path / "rep").glob(".*.tmp"))       # tidak ada sisa file sementara

    conf = copy.deepcopy(small)
    conf["race"]["min_avg_speed_mps"] = 20.0
    res = run_optimize(cfg, track_cfg=conf, rules_cfg=rules_cfg)
    assert res["status"] == "CONFIG_ERROR" and json.loads(f.read_text(encoding="utf-8"))["active"] is False
