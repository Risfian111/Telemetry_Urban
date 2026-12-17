import shutil

import numpy as np
import pytest

from src.data.ingest import (assign_track, build_dataset, make_run_id, process_file,
                             unwrap_ms_today)
from src.data.split import split_runs
from tests.conftest import simulate_run, write_vesc_csv

TRACKS = {"pocan": {"lat": -7.35, "lon": 112.7894, "radius_m": 1500},
          "ppns": {"lat": -7.2763, "lon": 112.7955, "radius_m": 1500}}


def test_unwrap_midnight():
    ms = np.array([86_399_800, 86_399_900, 0, 100])
    out = unwrap_ms_today(ms)
    assert np.all(np.diff(out) == 100)


def test_valid_run_accepted_and_speed_from_gps(tmp_path, cfg):
    p = write_vesc_csv(simulate_run(seed=1), tmp_path / "Running 1 Pocan.csv")
    df, rep = process_file(p, cfg, TRACKS)
    assert rep.status == "ok", rep.reasons
    assert rep.track_id == "pocan"
    assert rep.run_id == "running_1_pocan"
    # speed dari GPS (≈ v sebenarnya ≤ 7.6), bukan speed VESC yang salah skala (×3.1)
    assert df["speed_mps"].max() < 8.0
    assert abs(rep.wh_vesc - rep.wh_integrated) / rep.wh_vesc < 0.02
    assert set(df["phase"].unique()) <= {"drive", "coast", "stop", "other"}


def test_midnight_crossing_run_ok(tmp_path, cfg):
    p = write_vesc_csv(simulate_run(seed=2, start_ms=86_400_000 - 200_000), tmp_path / "late.csv")
    df, rep = process_file(p, cfg, TRACKS)
    assert rep.status == "ok", rep.reasons
    assert df["t_s"].is_monotonic_increasing


def test_excel_corrupted_rejected(tmp_path, cfg):
    raw = simulate_run(seed=3).astype(object)
    raw["gnss_lat"] = "703.000.021"           # pola rusak Excel yang ditemukan di data asli
    p = write_vesc_csv(raw, tmp_path / "rusak.csv")
    _, rep = process_file(p, cfg, TRACKS)
    assert rep.status == "rejected" and "non-numerik" in rep.reasons[0]


def test_energy_inconsistency_rejected(tmp_path, cfg):
    raw = simulate_run(seed=4)
    raw["watt_hours_used"] *= 10              # Wh ×10 seperti file rusak asli
    _, rep = process_file(write_vesc_csv(raw, tmp_path / "x10.csv"), cfg, TRACKS)
    assert rep.status == "rejected" and "ΔWh" in rep.reasons[0]


def test_missing_columns_rejected(tmp_path, cfg):
    raw = simulate_run(seed=5).drop(columns=["current_in"])
    _, rep = process_file(write_vesc_csv(raw, tmp_path / "skema_lain.csv"), cfg, TRACKS)
    assert rep.status == "rejected"


def test_duplicates_dropped(raw_dir, cfg):
    shutil.copy(raw_dir / "run_0.csv", raw_dir / "run_0 copy.csv")
    data, report = build_dataset(cfg, raw_dir, TRACKS)
    dup = report[report.status == "duplicate"]
    assert list(dup.file) == ["run_0.csv"] or list(dup.file) == ["run_0 copy.csv"]
    assert data["run_id"].nunique() == 6


def test_assign_track_unknown_far_away():
    assert assign_track(-6.2, 106.8, TRACKS) == "unknown"
    assert assign_track(-7.2765, 112.7956, TRACKS) == "ppns"


def test_make_run_id():
    assert make_run_id("Running 2 POCAN 14 Maret 2026.csv") == "running_2_pocan_14_maret_2026"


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


def test_assign_drivetrain():
    from src.data.ingest import assign_drivetrain
    bins = {"ratio_3300": [2500, 4500], "ratio_700": [500, 950]}
    assert assign_drivetrain(3319.0, bins) == "ratio_3300"
    assert assign_drivetrain(626.0, bins) == "ratio_700"
    assert assign_drivetrain(1500.0, bins) == "unknown"
    assert assign_drivetrain(float("nan"), bins) == "unknown"
