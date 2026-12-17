"""Ingest, kualitas telemetri, KPI energi, split.

Kasus reproduksi P1 (prompt revisi Des 2026):
  A. glitch gnss_gVel=100 m/s di indeks 600–609 → kode lama: jarak 754.45→847.89 m, Wh/km 6.207→5.523.
  B. gnss_posTime=−1 selama 60 s (koordinat terisi / nol) → kode lama menginterpolasi 60 s sebagai valid.
  C. GPS beku, timestamp ganda, rollover, gap VESC, reset counter/jam, arus negatif, file kosong,
     tanpa gerakan, NaN, run_id bentrok, sesi terfragmentasi.
"""
import shutil

import numpy as np
import pandas as pd
import pytest

from src.data.ingest import (assign_drivetrain, assign_track, build_dataset, build_timebase, make_run_id,
                             process_file, reason_counts, unwrap_ms_today, validate_gps)
from src.data.split import coverage_table, split_runs
from src.synthetic import simulate_run, write_vesc_csv

TRACKS = {"pocan": {"lat": -7.35, "lon": 112.7894, "radius_m": 1500},
          "ppns": {"lat": -7.2763, "lon": 112.7955, "radius_m": 1500}}


def _proc(df, tmp_path, cfg, name="x.csv"):
    return process_file(write_vesc_csv(df, tmp_path / name), cfg, TRACKS)


# ------------------------------------------------------------------ dasar (tes lama, kontrak sama)
def test_unwrap_midnight():
    ms = np.array([86_399_800, 86_399_900, 0, 100])
    out = unwrap_ms_today(ms)
    assert np.all(np.diff(out) == 100)


def test_valid_run_accepted_and_speed_from_gps(tmp_path, cfg):
    df, rep = _proc(simulate_run(seed=1), tmp_path, cfg, "Running 1 Pocan.csv")
    assert rep.status == "ok", rep.reasons
    assert rep.track_id == "pocan"
    assert rep.run_id == "running_1_pocan"
    # speed dari GPS (≈ v sebenarnya ≤ 7.6), bukan speed VESC yang salah skala (×3.1)
    assert df["speed_mps"].max() < 8.0
    assert rep.energy_rel_diff < 0.02
    assert set(df["phase"].unique()) <= {"drive", "coast", "stop", "other"}
    assert rep.comparable and rep.coverage > 0.98
    assert rep.km_per_kwh == pytest.approx(1000 / rep.wh_per_km)


def test_midnight_crossing_run_ok(tmp_path, cfg):
    ref = _proc(simulate_run(seed=2), tmp_path, cfg, "ref.csv")[1]
    df, rep = _proc(simulate_run(seed=2, start_ms=86_400_000 - 200_000), tmp_path, cfg, "late.csv")
    assert rep.status == "ok", rep.reasons
    assert rep.n_midnight_rollovers == 1 and rep.n_sessions == 1 and rep.n_clock_resets == 0
    assert df["t_s"].is_monotonic_increasing
    assert rep.distance_m == pytest.approx(ref.distance_m, rel=1e-3)


def test_excel_corrupted_rejected(tmp_path, cfg):
    raw = simulate_run(seed=3).astype(object)
    raw["gnss_lat"] = "703.000.021"           # pola rusak Excel yang ditemukan di data asli
    _, rep = _proc(raw, tmp_path, cfg, "rusak.csv")
    assert rep.status == "rejected" and "non-numerik" in rep.reasons[0] and rep.reason_codes == ["NON_NUMERIC"]


def test_energy_inconsistency_rejected(tmp_path, cfg):
    raw = simulate_run(seed=4)
    raw["watt_hours_used"] *= 10              # Wh ×10 seperti file rusak asli
    _, rep = _proc(raw, tmp_path, cfg, "x10.csv")
    assert rep.status == "rejected" and "ΔWh" in rep.reasons[0] and rep.reason_codes == ["ENERGY_INCONSISTENT"]


def test_missing_columns_rejected(tmp_path, cfg):
    _, rep = _proc(simulate_run(seed=5).drop(columns=["current_in"]), tmp_path, cfg, "skema_lain.csv")
    assert rep.status == "rejected" and rep.reason_codes == ["SCHEMA"]


def test_duplicates_dropped(raw_dir, cfg):
    shutil.copy(raw_dir / "run_0.csv", raw_dir / "run_0 copy.csv")
    data, report = build_dataset(cfg, raw_dir, TRACKS)
    dup = report[report.status == "duplicate"]
    assert len(dup) == 1 and dup.iloc[0].reason_codes == "DUPLICATE"
    assert data["run_id"].nunique() == 6
    counts = reason_counts(report)
    assert counts["DUPLICATE"] == 1 and counts["OK_FIT"] == 6


def test_assign_track_unknown_far_away():
    assert assign_track(-6.2, 106.8, TRACKS) == "unknown"
    assert assign_track(-7.2765, 112.7956, TRACKS) == "ppns"
    assert assign_track(float("nan"), 112.0, TRACKS) == "unknown"


def test_make_run_id():
    assert make_run_id("Running 2 POCAN 14 Maret 2026.csv") == "running_2_pocan_14_maret_2026"


def test_assign_drivetrain():
    bins = {"ratio_3300": [2500, 4500], "ratio_700": [500, 950]}
    assert assign_drivetrain(3319.0, bins) == "ratio_3300"
    assert assign_drivetrain(626.0, bins) == "ratio_700"
    assert assign_drivetrain(1500.0, bins) == "unknown"
    assert assign_drivetrain(float("nan"), bins) == "unknown"


# ------------------------------------------------------------------ A: glitch kecepatan GPS
def test_A_gps_speed_glitch_detected_and_kpi_preserved(tmp_path, cfg):
    base = simulate_run(seed=0, duration_s=120, dt=0.1)
    glitch = base.copy()
    glitch.loc[600:609, "gnss_gVel"] = 100.0
    _, ref = _proc(base, tmp_path, cfg, "ref.csv")
    _, rep = _proc(glitch, tmp_path, cfg, "glitch.csv")
    assert ref.status == rep.status == "ok"
    # glitch WAJIB terdeteksi (fix ditolak), bukan diam-diam masuk jarak
    assert rep.fix_reject_counts.get("speed_out_of_range", 0) >= 1
    # Fix yang ditolak diganti interpolasi antara dua fix tetangga (jeda 2 s ≤ max_fix_gap_s 2.5 s).
    # Toleransi 0.5%: galat interpolasi linear 1 s di kurva v(t) yang halus ≪ 0.5% jarak 120 s.
    # (Kode lama: +12.4% jarak, −11.0% Wh/km.)
    assert rep.distance_m == pytest.approx(ref.distance_m, rel=5e-3)
    assert rep.wh_per_km == pytest.approx(ref.wh_per_km, rel=5e-3)
    assert rep.gps_bridged_s >= 2.0 - 1e-6


def test_A2_plausible_single_fix_spike_rejected(tmp_path, cfg):
    base = simulate_run(seed=0, duration_s=300, dt=0.1)
    sp = base.copy()
    sp.loc[1500:1509, "gnss_gVel"] = sp.loc[1500, "gnss_gVel"] + 8.0     # +8 m/s selama 1 fix (< batas 20 m/s)
    _, ref = _proc(base, tmp_path, cfg, "ref.csv")
    _, rep = _proc(sp, tmp_path, cfg, "spike.csv")
    assert rep.fix_reject_counts.get("spike", 0) == 1
    assert rep.distance_m == pytest.approx(ref.distance_m, rel=5e-3)


# ------------------------------------------------------------------ B: posTime −1 selama 60 s
@pytest.mark.parametrize("zero_coords", [False, True])
def test_B_long_fix_loss_not_interpolated(tmp_path, cfg, zero_coords):
    base = simulate_run(seed=0, duration_s=300, dt=0.1)
    gap = base.copy()
    gap.loc[1000:1599, "gnss_posTime"] = -1
    if zero_coords:
        gap.loc[1000:1599, ["gnss_lat", "gnss_lon"]] = 0.0
    _, ref = _proc(base, tmp_path, cfg, "ref.csv")
    df, rep = _proc(gap, tmp_path, cfg, "gap.csv")
    assert rep.status == "ok"
    inside = df[(df.t_s > 101) & (df.t_s < 159)]
    assert len(inside) == 0                        # tidak ada baris berkecepatan "valid" di dalam jeda
    assert rep.time_comparable_s < ref.time_comparable_s - 55
    assert rep.distance_m < ref.distance_m - 300   # ~60 s × ~6 m/s tidak dihitung
    assert not rep.comparable and any("coverage" in r for r in rep.comparable_reasons)
    assert rep.fix_reject_counts.get("no_fix_postime", 0) >= 1


# ------------------------------------------------------------------ C: kasus lain
def test_C_frozen_postime_is_gap(tmp_path, cfg):
    df0 = simulate_run(seed=0, duration_s=300, dt=0.1)
    df0.loc[1000:1299, "gnss_posTime"] = df0.loc[1000, "gnss_posTime"]      # receiver beku 30 s
    df0.loc[1000:1299, "gnss_gVel"] = df0.loc[1000, "gnss_gVel"]
    df, rep = _proc(df0, tmp_path, cfg)
    assert len(df[(df.t_s > 101) & (df.t_s < 129)]) == 0
    assert rep.n_gps_segments >= 2


def test_C_frozen_position_while_moving_rejected(tmp_path, cfg):
    df0 = simulate_run(seed=0, duration_s=300, dt=0.1)
    df0.loc[1000:1299, ["gnss_lat", "gnss_lon"]] = df0.loc[1000, ["gnss_lat", "gnss_lon"]].to_numpy()
    _, rep = _proc(df0, tmp_path, cfg)
    assert rep.fix_reject_counts.get("frozen", 0) >= 25


def test_C_duplicate_timestamps_dropped(tmp_path, cfg):
    base = simulate_run(seed=0, duration_s=200, dt=0.1)
    dup = pd.concat([base, base.iloc[500:520]]).sort_index(kind="stable").reset_index(drop=True)
    _, ref = _proc(base, tmp_path, cfg, "ref.csv")
    _, rep = _proc(dup, tmp_path, cfg, "dup.csv")
    assert rep.rows_dup_time == 20
    assert rep.distance_m == pytest.approx(ref.distance_m, rel=1e-6)
    assert rep.wh_comparable == pytest.approx(ref.wh_comparable, rel=1e-6)


def test_C_vesc_gap_excluded_from_energy_and_distance(tmp_path, cfg):
    base = simulate_run(seed=0, duration_s=300, dt=0.1)
    gap = base.drop(index=range(1500, 1550)).reset_index(drop=True)          # 5 s log hilang
    _, ref = _proc(base, tmp_path, cfg, "ref.csv")
    _, rep = _proc(gap, tmp_path, cfg, "gap.csv")
    assert rep.n_vesc_gaps == 1 and rep.vesc_gap_s == pytest.approx(5.1, abs=0.05)
    # 5.1 s log hilang + ~1 s karena fix GPS di dalam gap juga hilang (segmen GPS berakhir di fix t=149 s)
    lost = ref.time_comparable_s - rep.time_comparable_s
    assert 5.1 - 0.15 <= lost <= 6.1 + 0.15
    # energi & jarak sama-sama tanpa interval gap → Wh/km tidak bias
    assert rep.wh_per_km == pytest.approx(ref.wh_per_km, rel=0.03)
    assert rep.wh_counter_session >= rep.wh_counter_valid         # counter sesi mencakup gap log (naik bila burn)


def test_C_clock_reset_new_session(tmp_path, cfg):
    df0 = simulate_run(seed=0, duration_s=300, dt=0.1)
    df0.loc[1500:, "ms_today"] = df0.loc[1500:, "ms_today"] - 5_000_000     # jam alat mundur (bukan tengah malam)
    df0.loc[1500:, "gnss_posTime"] = df0.loc[1500:, "gnss_posTime"] - 5_000_000
    df, rep = _proc(df0, tmp_path, cfg)
    assert rep.status == "ok"
    assert rep.n_clock_resets == 1 and rep.n_sessions == 2
    assert df["session_id"].nunique() == 2
    assert not rep.comparable


def test_C_session_gap_splits_sessions(tmp_path, cfg):
    df0 = simulate_run(seed=0, duration_s=300, dt=0.1)
    df0.loc[1500:, ["ms_today", "gnss_posTime"]] += 120_000                  # jeda 2 menit di tengah
    _, rep = _proc(df0, tmp_path, cfg)
    assert rep.n_sessions == 2 and rep.n_vesc_gaps == 0
    assert rep.time_total_s == pytest.approx(299.9 - 0.1, abs=0.2)          # jeda antar-sesi tidak dihitung


def test_C_energy_counter_reset(tmp_path, cfg):
    base = simulate_run(seed=0, duration_s=300, dt=0.1)
    rs = base.copy()
    rs.loc[1500:, "watt_hours_used"] -= rs.loc[1500, "watt_hours_used"]      # counter VESC di-reset
    _, ref = _proc(base, tmp_path, cfg, "ref.csv")
    _, rep = _proc(rs, tmp_path, cfg, "reset.csv")
    assert rep.status == "ok" and rep.n_counter_resets == 1
    assert rep.wh_counter_valid == pytest.approx(ref.wh_counter_valid, rel=0.01)
    assert rep.wh_per_km == pytest.approx(ref.wh_per_km, rel=1e-9)


def test_C_negative_current_regen_separated(tmp_path, cfg):
    df0 = simulate_run(seed=0, duration_s=300, dt=0.1)
    coast = df0.index[(df0.current_in == 0) & (df0.index > 500)][:100]
    df0.loc[coast, "current_in"] = -2.0                                    # regenerasi 2 A
    df0["watt_hours_charged"] = np.cumsum(np.where(df0.current_in < 0, -df0.current_in * df0.input_voltage, 0)
                                          * 0.1 / 3600)
    _, rep = _proc(df0, tmp_path, cfg)
    assert rep.status == "ok"
    assert rep.wh_regen_valid == pytest.approx(100 * 2 * 58.5 * 0.1 / 3600, rel=0.05)
    assert rep.wh_charged_counter_valid == pytest.approx(rep.wh_regen_valid, rel=0.05)
    assert rep.wh_comparable < rep.wh_out_valid                            # Wh/km memakai energi NETO


def test_C_empty_files(tmp_path, cfg):
    (tmp_path / "kosong.csv").write_text("")
    _, rep = process_file(tmp_path / "kosong.csv", cfg, TRACKS)
    assert rep.status == "rejected" and rep.reason_codes == ["EMPTY"]
    header = ";".join(simulate_run(seed=0, duration_s=1).columns) + "\n"
    (tmp_path / "header.csv").write_text(header)
    _, rep = process_file(tmp_path / "header.csv", cfg, TRACKS)
    assert rep.status == "rejected" and rep.reason_codes == ["EMPTY"]


def test_C_run_without_motion(tmp_path, cfg):
    _, rep = _proc(simulate_run(seed=0, duration_s=200, p_burn=100.0), tmp_path, cfg)   # P < β → diam
    assert rep.status == "rejected" and rep.reason_codes == ["NOT_MOVING"]


def test_C_nan_and_inf_values(tmp_path, cfg):
    base = simulate_run(seed=0, duration_s=300, dt=0.1)
    bad = base.astype(object)
    bad.loc[700:704, "current_in"] = np.nan
    bad.loc[900, "input_voltage"] = "inf"
    bad.loc[1100, "current_in"] = 500.0                                     # lonjakan arus di luar batas fisik
    _, ref = _proc(base, tmp_path, cfg, "ref.csv")
    _, rep = _proc(bad, tmp_path, cfg, "nan.csv")
    assert rep.status == "ok" and rep.rows_invalid_signal == 7
    # interval di kiri-kanan baris invalid dibuang dari energi DAN jarak (tidak dijahit)
    assert rep.time_comparable_s == pytest.approx(ref.time_comparable_s - (6 + 2 + 2) * 0.1, abs=0.05)
    assert rep.wh_per_km == pytest.approx(ref.wh_per_km, rel=0.01)


def test_C_zero_one_two_fixes_no_crash(tmp_path, cfg):
    gc = cfg["ingest"]["gps"]
    t = np.arange(0, 30, 0.1)
    for n_fix in (0, 1, 2):
        pt = np.full(len(t), -1.0)
        for k in range(n_fix):
            pt[k * 10:] = 36_000_000 + k * 1000
        g = validate_gps(t, np.zeros(len(t), int), pt, np.full(len(t), 5.0), np.full(len(t), -7.35),
                         np.full(len(t), 112.79), None, gc)
        assert np.isnan(g.speed).all() and g.n_segments == 0
    df0 = simulate_run(seed=0, duration_s=120, dt=0.1)
    df0.loc[20:, "gnss_posTime"] = -1                                       # hanya 2 fix
    _, rep = _proc(df0, tmp_path, cfg)
    assert rep.status == "rejected" and rep.reason_codes == ["GPS_INSUFFICIENT"]


def test_C_run_id_collision_kept_separate(tmp_path, cfg):
    d = tmp_path / "raw"
    d.mkdir()
    write_vesc_csv(simulate_run(seed=1, duration_s=200), d / "Run 1.csv")
    write_vesc_csv(simulate_run(seed=2, duration_s=200, start_ms=50_000_000), d / "run_1.csv")
    for i in (3, 4):
        write_vesc_csv(simulate_run(seed=i, duration_s=200, start_ms=10_000_000 * i), d / f"other_{i}.csv")
    data, rep = build_dataset(cfg, d, TRACKS)
    ids = rep[rep.file.isin(["Run 1.csv", "run_1.csv"])].run_id.tolist()
    assert len(set(ids)) == 2 and all(i.startswith("run_1__") for i in ids)
    assert data["run_id"].nunique() == 4


def test_C_fragmented_overlapping_export_flagged(tmp_path, cfg):
    d = tmp_path / "raw"
    d.mkdir()
    full = simulate_run(seed=1, duration_s=600)
    write_vesc_csv(full.iloc[:4000], d / "a_part1.csv")
    write_vesc_csv(full.iloc[1000:6000], d / "b_export_ulang.csv")
    write_vesc_csv(simulate_run(seed=2, duration_s=300, start_ms=60_000_000), d / "c_lain.csv")
    _, rep = build_dataset(cfg, d, TRACKS)
    r = rep.set_index("file")
    assert r.loc["b_export_ulang.csv", "status"] == "duplicate"
    assert "OVERLAP" in r.loc["b_export_ulang.csv", "reason_codes"]


def test_timebase_distinguishes_events():
    ms = np.array([100, 200, 200, 300, 1800, 1900, 400_000, 400_100, 50, 150], float)
    tb = build_timebase(ms, max_gap_s=1.0, session_gap_s=30.0, midnight_window_s=600)
    assert tb.dup.sum() == 1 and tb.gaps == 1 and tb.resets == 1
    assert tb.session.max() == 2                                            # jeda 398 s + reset jam
    assert np.all(np.diff(tb.t[~tb.dup]) > 0)


# ------------------------------------------------------------------ split
def test_split_by_run_no_leak_and_stratified():
    runs = {f"p{i}": "pocan" for i in range(10)} | {f"s{i}": "ppns" for i in range(5)} | {"g0": "gbt", "g1": "gbt"}
    s1 = split_runs(runs, 42, 0.15, 0.15)
    s2 = split_runs(runs, 42, 0.15, 0.15)
    assert s1 == s2                                    # deterministik
    assert set(s1) == set(runs)                        # tiap run tepat satu split
    for track in ("pocan", "ppns"):
        parts = {s1[r] for r, t in runs.items() if t == track}
        assert parts == {"train", "val", "test"}
    assert sorted(s1[r] for r in ("g0", "g1")) == ["test", "train"]


def test_split_needs_three_runs():
    with pytest.raises(ValueError):
        split_runs({"a": "x", "b": "x"}, 0, 0.15, 0.15)


def test_split_never_returns_empty_val():
    runs = {"a": "x", "b": "x", "c": "y", "d": "y", "e": "y2", "f": "y2"}   # tiap lintasan 2 run → val kosong
    s = split_runs(runs, 0, 0.15, 0.15)
    assert set(s.values()) == {"train", "val", "test"}
    s = split_runs({"a": "x", "b": "y", "c": "z"}, 0, 0.15, 0.15)           # 3 lintasan × 1 run
    assert sorted(s.values()) == ["test", "train", "val"]


def test_coverage_table(raw_dir, cfg):
    _, rep = build_dataset(cfg, raw_dir, TRACKS)
    rep["split"] = ["train", "train", "train", "train", "val", "test"]
    t = coverage_table(rep)
    assert t.iloc[0][["train", "val", "test", "total", "comparable"]].tolist() == [4, 1, 1, 6, 6]
