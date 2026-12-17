"""Ingest log VESC mentah → dataset bersih per-baris + laporan kualitas per-file.

Keputusan desain (berdasarkan inspeksi data asli, Des 2026):
- `speed_meters_per_sec` dari VESC TIDAK dipakai: rasio erpm/speed berubah 188…7665 antar file
  (setting roda/gear di VESC berbeda tiap sesi). Kecepatan diambil dari GPS (`gnss_gVel`, ~1 Hz),
  diinterpolasi ke rate VESC (~10 Hz).
- File yang di-save ulang lewat Excel (angka jadi "703.000.021", Wh ×10) ditolak lewat dua cek:
  sel non-numerik dan konsistensi ΔWh_VESC vs ∫V·I dt.
- File dengan isi identik (beda nama) hanya diambil sekali → mencegah run yang sama masuk train & test.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DAY_MS = 86_400_000

# Kolom opsional yang ikut dibawa bila ada (tidak wajib).
OPTIONAL_COLUMNS = ["temp_motor", "temp_mos_max", "tacho_meters", "gnss_alt"]


@dataclass
class FileReport:
    file: str
    status: str = "ok"                    # ok | rejected | duplicate
    reasons: list[str] = field(default_factory=list)
    run_id: str = ""
    track_id: str = ""
    drivetrain_id: str = ""
    duplicate_of: str = ""
    rows_raw: int = 0
    rows_clean: int = 0
    wh_vesc: float = float("nan")
    wh_integrated: float = float("nan")
    moving_s: float = 0.0
    distance_m: float = 0.0
    wh_per_km: float = float("nan")
    avg_moving_speed_mps: float = float("nan")
    coast_fraction: float = float("nan")  # fraksi waktu bergerak yang coasting
    erpm_per_mps: float = float("nan")    # rasio drivetrain (berubah antar sesi)

    def reject(self, reason: str) -> "FileReport":
        self.status = "rejected"
        self.reasons.append(reason)
        return self

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        d["reasons"] = "; ".join(self.reasons)
        return d


def file_md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def make_run_id(name: str) -> str:
    stem = Path(name).stem.strip()
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").lower()


def unwrap_ms_today(ms: np.ndarray) -> np.ndarray:
    """ms_today reset ke 0 saat lewat tengah malam (ada run 23:57 → 00:xx)."""
    ms = ms.astype(float).copy()
    jumps = np.diff(ms, prepend=ms[0]) < -DAY_MS / 2
    return ms + np.cumsum(jumps) * DAY_MS


def gps_speed_and_accel(t: np.ndarray, pos_time: np.ndarray, gvel: np.ndarray,
                        valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ambil fix GPS (baris saat gnss_posTime berubah), interpolasi ke semua baris.

    Return (speed, accel, is_fix). Di luar rentang fix → NaN.
    """
    changed = np.r_[True, pos_time[1:] != pos_time[:-1]]
    is_fix = changed & valid & np.isfinite(gvel)
    tf, vf = t[is_fix], gvel[is_fix]
    # buang timestamp fix duplikat
    keep = np.r_[True, np.diff(tf) > 1e-6]
    tf, vf = tf[keep], vf[keep]
    n = len(t)
    if len(tf) < 3:
        nan = np.full(n, np.nan)
        return nan, nan, np.zeros(n, bool)
    af = np.gradient(vf, tf)
    speed = np.interp(t, tf, vf, left=np.nan, right=np.nan)
    accel = np.interp(t, tf, af, left=np.nan, right=np.nan)
    fix_mask = np.zeros(n, bool)
    fix_mask[np.flatnonzero(is_fix)[keep]] = True
    return speed, accel, fix_mask


def assign_track(lat: float, lon: float, known_tracks: dict[str, dict]) -> str:
    """Lintasan terdekat dari centroid GPS run, dalam radius; selain itu 'unknown'."""
    best, best_d = "unknown", float("inf")
    for name, t in (known_tracks or {}).items():
        dy = (lat - t["lat"]) * 111_320.0
        dx = (lon - t["lon"]) * 111_320.0 * np.cos(np.radians(t["lat"]))
        dist = float(np.hypot(dx, dy))
        if dist <= t.get("radius_m", 1500) and dist < best_d:
            best, best_d = name, dist
    return best


def assign_drivetrain(erpm_per_mps: float, bins: dict[str, list[float]] | None) -> str:
    if not np.isfinite(erpm_per_mps):
        return "unknown"
    for name, (lo, hi) in (bins or {}).items():
        if lo <= erpm_per_mps < hi:
            return name
    return "unknown"


def process_file(p: Path, cfg: dict[str, Any],
                 known_tracks: dict[str, dict] | None = None) -> tuple[pd.DataFrame | None, FileReport]:
    ic = cfg["ingest"]
    rep = FileReport(file=p.name, run_id=make_run_id(p.name))

    raw = pd.read_csv(p, sep=ic["delimiter"], dtype=str, low_memory=False)
    rep.rows_raw = len(raw)
    missing = [c for c in ic["required_columns"] if c not in raw.columns]
    if missing:
        return None, rep.reject(f"kolom wajib tidak ada: {missing[:5]}{'…' if len(missing) > 5 else ''}")

    cols = ic["required_columns"] + [c for c in OPTIONAL_COLUMNS if c in raw.columns]
    df = pd.DataFrame(index=raw.index)
    bad_cols = []
    for c in cols:
        s = raw[c].str.strip()
        num = pd.to_numeric(s, errors="coerce")
        non_numeric = num.isna() & s.notna() & (s != "")
        if c in ic["required_columns"] and non_numeric.mean() > ic["max_non_numeric_fraction"]:
            bad_cols.append(c)
        df[c] = num
    if bad_cols:
        return None, rep.reject(f"nilai non-numerik (kemungkinan di-save ulang Excel) di {bad_cols}")

    df = df.dropna(subset=["ms_today"])
    df["t_s"] = unwrap_ms_today(df["ms_today"].to_numpy()) / 1000.0
    df = df.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
    df["t_s"] -= df["t_s"].iloc[0]
    t = df["t_s"].to_numpy()

    dt = np.diff(t, prepend=t[0])
    dt[(dt < 0) | (dt > ic["max_gap_s"])] = 0.0
    df["dt_s"] = dt

    # --- cek konsistensi energi (pakai semua baris, sebelum filter) ---
    v_in = df["input_voltage"].fillna(0).to_numpy()
    i_in = df["current_in"].fillna(0).to_numpy()
    rep.wh_integrated = float(np.sum(v_in * i_in * dt) / 3600.0)
    wh = df["watt_hours_used"].dropna()
    rep.wh_vesc = float(wh.max() - wh.min()) if len(wh) else float("nan")
    if not np.isfinite(rep.wh_vesc) or rep.wh_vesc < 0.5:
        return None, rep.reject(f"energi terpakai ~0 ({rep.wh_vesc:.2f} Wh) — bukan run")
    rel = abs(rep.wh_vesc - rep.wh_integrated) / rep.wh_vesc
    if rel > ic["energy_consistency_tol"]:
        return None, rep.reject(
            f"ΔWh VESC {rep.wh_vesc:.1f} ≠ ∫V·I dt {rep.wh_integrated:.1f} (selisih {rel:.0%})")

    # --- GPS ---
    lat, lon = df["gnss_lat"].to_numpy(), df["gnss_lon"].to_numpy()
    valid = (np.abs(lat) > 0.01) & (np.abs(lon) > 0.01)
    if valid.mean() < ic["min_gps_valid_fraction"]:
        return None, rep.reject(f"GPS valid hanya {valid.mean():.0%}")
    speed, accel, is_fix = gps_speed_and_accel(
        t, df["gnss_posTime"].to_numpy(), df["gnss_gVel"].to_numpy(), valid)
    df["speed_mps"], df["accel_mps2"], df["gps_fix"] = speed, accel, is_fix
    df["power_in_w"] = df["input_voltage"] * df["current_in"]

    # --- fase ---
    moving = df["speed_mps"] >= ic["moving_speed_mps"]
    phase = np.where(~moving, "stop",
             np.where(df["current_in"] > ic["drive_current_min_a"], "drive",
             np.where(df["current_in"].abs() < ic["coast_current_max_a"], "coast", "other")))
    df["phase"] = phase

    # --- KPI run: dihitung SEBELUM filter baris, supaya jarak/waktu tidak berkurang oleh glitch ---
    mv_all = df["phase"] != "stop"
    rep.moving_s = float(df.loc[mv_all, "dt_s"].sum())
    if rep.moving_s < ic["min_moving_seconds"]:
        return None, rep.reject(f"bergerak hanya {rep.moving_s:.0f} s")
    rep.distance_m = float((df["speed_mps"].fillna(0) * df["dt_s"]).sum())
    rep.wh_per_km = rep.wh_vesc / (rep.distance_m / 1000.0) if rep.distance_m > 0 else float("nan")
    rep.avg_moving_speed_mps = rep.distance_m / rep.moving_s
    rep.coast_fraction = float(df.loc[df["phase"] == "coast", "dt_s"].sum() / rep.moving_s)

    # --- filter fisik per baris (untuk training) ---
    keep = df["speed_mps"].notna() & df["accel_mps2"].notna()
    for c, (lo, hi) in ic["physical_bounds"].items():
        keep &= df[c].between(lo, hi)
    df = df[keep].reset_index(drop=True)
    rep.rows_clean = len(df)
    mv = df["phase"] != "stop"
    drv = (df["phase"] == "drive") & (df["speed_mps"] > 2)
    if drv.any():
        rep.erpm_per_mps = float((df.loc[drv, "erpm"] / df.loc[drv, "speed_mps"]).median())

    mv_rows = df.loc[mv]
    rep.track_id = assign_track(float(mv_rows["gnss_lat"].median()),
                                float(mv_rows["gnss_lon"].median()), known_tracks)
    rep.drivetrain_id = assign_drivetrain(rep.erpm_per_mps, cfg.get("drivetrains"))
    df.insert(0, "drivetrain_id", rep.drivetrain_id)
    df.insert(0, "track_id", rep.track_id)
    df.insert(0, "run_id", rep.run_id)
    return df, rep


def build_dataset(cfg: dict[str, Any], raw_dir: Path,
                  known_tracks: dict[str, dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Proses semua CSV di raw_dir. Return (dataset bersih, laporan per-file)."""
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Tidak ada CSV di {raw_dir}")
    seen: dict[str, str] = {}
    frames, reports = [], []
    for p in files:
        h = file_md5(p)
        if h in seen:
            rep = FileReport(file=p.name, status="duplicate", duplicate_of=seen[h],
                             reasons=[f"isi identik dengan {seen[h]}"])
            reports.append(rep)
            continue
        seen[h] = p.name
        try:
            df, rep = process_file(p, cfg, known_tracks)
        except Exception as e:  # file rusak tak terduga → tolak, jangan hentikan pipeline
            df, rep = None, FileReport(file=p.name).reject(f"error parse: {e!r}")
        reports.append(rep)
        if df is not None:
            frames.append(df)
    if not frames:
        raise RuntimeError("Semua file ditolak quality gate")
    data = pd.concat(frames, ignore_index=True)
    report = pd.DataFrame([r.to_row() for r in reports])
    return data, report
