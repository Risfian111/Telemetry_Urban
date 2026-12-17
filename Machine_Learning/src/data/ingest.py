"""Ingest log VESC mentah → dataset bersih per-baris + laporan kualitas per-file.

Prinsip (revisi Des 2026):
- Kecepatan dari GPS (`gnss_gVel`), BUKAN `speed_meters_per_sec` VESC (rasio erpm/speed berubah
  188…7665 antar file karena setting roda/gear berbeda).
- Semua KPI dihitung per INTERVAL antar-baris. Interval valid bila (a) jeda VESC ≤ max_vesc_gap_s,
  dalam sesi yang sama, kedua baris lolos batas fisik, dan (b) kedua ujungnya berada di segmen GPS
  yang sama (fix valid, jarak antar-fix ≤ max_fix_gap_s, tanpa lonjakan). Energi DAN jarak
  diintegrasikan pada interval yang SAMA → Wh/km tidak bisa "membaik" karena lonjakan atau gap.
- Baris yang ditolak tidak pernah "dijahit": interval di kiri-kanannya ikut tidak valid.
- Fix GPS divalidasi sebelum interpolasi/turunan: posTime negatif/hilang/beku/mundur, koordinat nol,
  hAcc buruk, kecepatan di luar batas, spike, latensi.
- File hasil save-ulang Excel ditolak (non-numerik, ΔWh tak konsisten); isi identik dideduplikasi.

Satuan: waktu [s], kecepatan [m/s], akselerasi [m/s²], daya [W], energi [Wh], jarak [m].

Definisi counter VESC (ASUMSI dari firmware VESC, belum diverifikasi dengan alat ukur independen):
`watt_hours_used` naik hanya saat daya baterai positif (keluar), `watt_hours_charged` saat regenerasi.
Karena itu konsistensi diuji terhadap ∫max(V·I,0) dt. Wh/km memakai energi NETO ∫V·I dt.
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
RESET_OFFSET_S = 1.0          # jarak waktu buatan setelah reset jam alat (durasi sebenarnya tak diketahui)

# Kolom opsional yang ikut dibawa bila ada (tidak wajib).
OPTIONAL_COLUMNS = ["watt_hours_charged", "gnss_hAcc", "temp_motor", "temp_mos_max", "tacho_meters",
                    "gnss_alt"]
VESC_SIGNAL_COLUMNS = ["input_voltage", "current_in", "current_motor", "duty_cycle", "erpm"]

# Kode alasan penolakan (dihitung di laporan ingest)
EMPTY, SCHEMA, NON_NUMERIC, NO_TIME, NO_ENERGY, ENERGY_INCONSISTENT = (
    "EMPTY", "SCHEMA", "NON_NUMERIC", "NO_TIME", "NO_ENERGY", "ENERGY_INCONSISTENT")
GPS_INSUFFICIENT, NOT_MOVING, PARSE_ERROR, DUPLICATE, OVERLAP = (
    "GPS_INSUFFICIENT", "NOT_MOVING", "PARSE_ERROR", "DUPLICATE", "OVERLAP")


@dataclass
class FileReport:
    file: str
    md5: str = ""
    status: str = "ok"                    # ok | rejected | duplicate
    reasons: list[str] = field(default_factory=list)
    reason_codes: list[str] = field(default_factory=list)
    run_id: str = ""
    track_id: str = ""
    drivetrain_id: str = ""
    duplicate_of: str = ""
    # --- baris & waktu ---
    rows_raw: int = 0
    rows_nan_time: int = 0
    rows_dup_time: int = 0
    rows_invalid_signal: int = 0          # baris di luar batas fisik / non-finite
    n_sessions: int = 0
    n_midnight_rollovers: int = 0
    n_clock_resets: int = 0
    n_vesc_gaps: int = 0
    vesc_gap_s: float = 0.0
    time_total_s: float = 0.0             # jumlah rentang sesi (termasuk gap di dalam sesi)
    time_comparable_s: float = 0.0        # waktu interval valid VESC + GPS
    coverage: float = 0.0                 # time_comparable / time_total
    missing_s: float = 0.0                # time_total − time_comparable
    moving_s: float = 0.0                 # waktu bergerak pada interval valid
    # --- GPS ---
    n_fix_candidates: int = 0
    n_fixes_used: int = 0
    n_fixes_rejected: int = 0
    fix_reject_counts: dict[str, int] = field(default_factory=dict)
    n_gps_segments: int = 0
    gps_bridged_s: float = 0.0            # jeda antar-fix 1.5–max_fix_gap_s yang diinterpolasi
    gps_covered_s: float = 0.0
    # --- energi [Wh] ---
    wh_counter_session: float = float("nan")   # Σ kenaikan watt_hours_used dalam sesi (termasuk gap log)
    wh_counter_valid: float = float("nan")     # Σ kenaikan counter pada interval VESC valid
    n_counter_resets: int = 0
    wh_out_valid: float = float("nan")         # ∫max(V·I,0) dt pada interval VESC valid
    wh_regen_valid: float = float("nan")       # ∫max(−V·I,0) dt
    wh_charged_counter_valid: float = float("nan")
    energy_rel_diff: float = float("nan")
    wh_comparable: float = float("nan")        # ∫V·I dt NETO pada interval valid VESC+GPS
    distance_m: float = 0.0                    # ∫v dt pada interval yang sama
    wh_per_km: float = float("nan")
    km_per_kwh: float = float("nan")
    avg_moving_speed_mps: float = float("nan")
    coast_fraction: float = float("nan")
    erpm_per_mps: float = float("nan")
    # --- kelayakan ---
    fit_ok: bool = False
    comparable: bool = False
    comparable_reasons: list[str] = field(default_factory=list)

    def reject(self, code: str, reason: str) -> "FileReport":
        self.status = "rejected"
        self.reason_codes.append(code)
        self.reasons.append(reason)
        return self

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        d["reasons"] = "; ".join(self.reasons)
        d["reason_codes"] = ";".join(self.reason_codes)
        d["comparable_reasons"] = "; ".join(self.comparable_reasons)
        d["fix_reject_counts"] = ";".join(f"{k}={v}" for k, v in sorted(self.fix_reject_counts.items()))
        return d


def file_md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def make_run_id(name: str) -> str:
    stem = Path(name).stem.strip()
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").lower()


def unwrap_ms_today(ms: np.ndarray) -> np.ndarray:
    """Unwrap sederhana: lompatan mundur > 12 jam = rollover tengah malam (dipakai untuk posTime)."""
    ms = ms.astype(float).copy()
    jumps = np.diff(ms, prepend=ms[0]) < -DAY_MS / 2
    return ms + np.cumsum(jumps) * DAY_MS


@dataclass
class TimeBase:
    t: np.ndarray            # detik, monoton naik
    session: np.ndarray      # id sesi per baris
    brk: np.ndarray          # True = interval (i−1 → i) melintasi batas sesi/reset/gap
    dup: np.ndarray          # True = timestamp sama dengan baris sebelumnya (dibuang)
    rollovers: int
    resets: int
    gaps: int
    gap_s: float


def build_timebase(ms: np.ndarray, max_gap_s: float, session_gap_s: float, midnight_window_s: float) -> TimeBase:
    """Basis waktu per baris dari ms_today, membedakan rollover, reset jam, sesi baru, gap, duplikat."""
    n = len(ms)
    t = np.zeros(n)
    sess = np.zeros(n, int)
    brk = np.zeros(n, bool)
    dup = np.zeros(n, bool)
    rollovers = resets = gaps = 0
    gap_s = 0.0
    win = midnight_window_s * 1000.0
    s = 0
    for i in range(1, n):
        d = ms[i] - ms[i - 1]
        step = None
        if d < 0:
            if ms[i - 1] > DAY_MS - win and ms[i] < win:      # rollover tengah malam
                d += DAY_MS
                rollovers += 1
            else:                                              # reset jam alat → sesi baru
                resets += 1
                s += 1
                brk[i] = True
                step = RESET_OFFSET_S
        if step is None:
            if d == 0:
                dup[i] = True
                t[i], sess[i] = t[i - 1], s
                continue
            step = d / 1000.0
            if step > session_gap_s:
                s += 1
                brk[i] = True
            elif step > max_gap_s:
                brk[i] = True
                gaps += 1
                gap_s += step
        t[i] = t[i - 1] + step
        sess[i] = s
    return TimeBase(t, sess, brk, dup, rollovers, resets, gaps, gap_s)


# ------------------------------------------------------------------ GPS
@dataclass
class GpsResult:
    speed: np.ndarray        # m/s per baris (NaN di luar segmen GPS valid)
    accel: np.ndarray        # m/s² per baris
    seg: np.ndarray          # id segmen GPS per baris (−1 = tidak ada)
    is_fix: np.ndarray       # baris tempat fix yang DIPAKAI tiba
    n_candidates: int
    n_used: int
    rejected: dict[str, int]
    n_segments: int
    bridged_s: float
    covered_s: float


def _coords_ok(lat, lon):
    return (np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) > 0.01) & (np.abs(lon) > 0.01)
            & (np.abs(lat) <= 90) & (np.abs(lon) <= 180))


def validate_gps(t: np.ndarray, session: np.ndarray, pos_time: np.ndarray, gvel: np.ndarray,
                 lat: np.ndarray, lon: np.ndarray, hacc: np.ndarray | None, gc: dict[str, Any]) -> GpsResult:
    """Pilih fix GPS valid, bentuk segmen kontinu, interpolasi kecepatan ke baris VESC di dalam segmen."""
    n = len(t)
    rejected: dict[str, int] = {}

    def rej(name: str, mask: np.ndarray):
        k = int(np.sum(mask))
        if k:
            rejected[name] = rejected.get(name, 0) + k

    # kandidat fix: baris tempat posTime berubah (baris VESC berulang di antara fix 1 Hz itu wajar)
    pt = pos_time.astype(float)
    changed = np.r_[True, (pt[1:] != pt[:-1]) | (session[1:] != session[:-1])]
    cand = changed & np.isfinite(pt)
    no_fix = cand & (pt < 0)                  # posTime −1 = receiver belum/tidak punya fix
    rej("no_fix_postime", no_fix)
    cand &= ~no_fix
    n_candidates = int(cand.sum())
    idx = np.flatnonzero(cand)

    ok = np.ones(len(idx), bool)
    c_ok = _coords_ok(lat[idx], lon[idx])
    rej("coords", ~c_ok)
    ok &= c_ok
    v = gvel[idx].astype(float)
    v_ok = np.isfinite(v) & (v >= 0) & (v <= gc["max_speed_mps"])
    rej("speed_out_of_range", ok & ~v_ok)
    ok &= v_ok
    if hacc is not None:
        h = hacc[idx]
        h_bad = np.isfinite(h) & (h > gc["max_hacc_m"])
        rej("hacc", ok & h_bad)
        ok &= ~h_bad

    # waktu fix pada jam VESC = posTime + offset median per sesi (lebih presisi dari waktu tiba)
    tf = np.full(len(idx), np.nan)
    unit = gc["postime_unit_s"]
    for s in np.unique(session[idx]):
        m = ok & (session[idx] == s)
        if not m.any():
            continue
        pts = unwrap_ms_today(pt[idx][m]) * unit
        off = np.median(t[idx][m] - pts)
        tf[np.flatnonzero(m)] = pts + off
    lat_bad = ok & (np.abs(t[idx] - tf) > gc["max_fix_latency_s"])
    rej("latency", lat_bad)
    ok &= ~lat_bad

    # urutan posTime harus naik; posisi beku saat bergerak = receiver macet
    sel = np.flatnonzero(ok)
    keep = np.ones(len(sel), bool)
    last = None
    for j, k in enumerate(sel):
        if last is not None and session[idx[k]] == session[idx[last]]:
            if tf[k] <= tf[last] + 1e-6:
                keep[j] = False
                rejected["order"] = rejected.get("order", 0) + 1
                continue
            if (lat[idx[k]] == lat[idx[last]] and lon[idx[k]] == lon[idx[last]]
                    and v[k] > gc["frozen_min_speed_mps"]):
                keep[j] = False
                rejected["frozen"] = rejected.get("frozen", 0) + 1
                continue
        last = k
    sel = sel[keep]

    # spike: fix tunggal yang melonjak lalu kembali (|a| > batas di kedua sisi, tanda berlawanan)
    amax = gc["max_accel_mps2"]
    for _ in range(3):
        if len(sel) < 3:
            break
        tt, vv, ss = tf[sel], v[sel], session[idx[sel]]
        a1 = np.diff(vv) / np.diff(tt)
        prev_a, next_a = a1[:-1], a1[1:]
        same = (ss[1:-1] == ss[:-2]) & (ss[1:-1] == ss[2:])
        spike = same & (np.abs(prev_a) > amax) & (np.abs(next_a) > amax) & (np.sign(prev_a) != np.sign(next_a))
        if not spike.any():
            break
        rejected["spike"] = rejected.get("spike", 0) + int(spike.sum())
        sel = np.delete(sel, np.flatnonzero(spike) + 1)

    # segmen: putus bila beda sesi, jeda antar-fix terlalu panjang, atau lompatan kecepatan tersisa
    seg_of_fix = np.full(len(sel), -1)
    sid = -1
    for j in range(len(sel)):
        if j == 0:
            sid += 1
        else:
            k0, k1 = sel[j - 1], sel[j]
            gap = tf[k1] - tf[k0]
            jump = abs(v[k1] - v[k0]) / gap > amax if gap > 0 else True
            if session[idx[k1]] != session[idx[k0]] or gap > gc["max_fix_gap_s"] or jump:
                sid += 1
        seg_of_fix[j] = sid

    speed = np.full(n, np.nan)
    accel = np.full(n, np.nan)
    seg_row = np.full(n, -1)
    is_fix = np.zeros(n, bool)
    used = 0
    bridged = covered = 0.0
    n_seg = 0
    short = 0
    for s in np.unique(seg_of_fix):
        js = sel[seg_of_fix == s]
        if len(js) < gc["min_fixes_per_segment"]:
            short += len(js)
            continue
        tt, vv = tf[js], v[js]
        aa = np.gradient(vv, tt)
        rows = np.flatnonzero((t >= tt[0]) & (t <= tt[-1]) & (session == session[idx[js[0]]]))
        speed[rows] = np.interp(t[rows], tt, vv)
        accel[rows] = np.interp(t[rows], tt, aa)
        seg_row[rows] = n_seg
        is_fix[idx[js]] = True
        dts = np.diff(tt)
        bridged += float(dts[dts > 1.5].sum())
        covered += float(tt[-1] - tt[0])
        used += len(js)
        n_seg += 1
    if short:
        rejected["short_segment"] = rejected.get("short_segment", 0) + short
    return GpsResult(speed, accel, seg_row, is_fix, n_candidates, used, rejected, n_seg, bridged, covered)


def assign_track(lat: float, lon: float, known_tracks: dict[str, dict]) -> str:
    """Lintasan terdekat dari centroid GPS run, dalam radius; selain itu 'unknown'."""
    best, best_d = "unknown", float("inf")
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return best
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


def _read_raw(p: Path, delimiter: str) -> pd.DataFrame | None:
    try:
        return pd.read_csv(p, sep=delimiter, dtype=str, low_memory=False)
    except pd.errors.EmptyDataError:
        return None


def process_file(p: Path, cfg: dict[str, Any], known_tracks: dict[str, dict] | None = None,
                 run_id: str | None = None) -> tuple[pd.DataFrame | None, FileReport]:
    ic = cfg["ingest"]
    tc, gc = ic["time"], ic["gps"]
    rep = FileReport(file=p.name, run_id=run_id or make_run_id(p.name))

    raw = _read_raw(p, ic["delimiter"])
    if raw is None or len(raw) == 0:
        return None, rep.reject(EMPTY, "file kosong")
    rep.rows_raw = len(raw)
    missing = [c for c in ic["required_columns"] if c not in raw.columns]
    if missing:
        return None, rep.reject(SCHEMA, f"kolom wajib tidak ada: {missing[:5]}{'…' if len(missing) > 5 else ''}")

    cols = ic["required_columns"] + [c for c in OPTIONAL_COLUMNS if c in raw.columns]
    df = pd.DataFrame(index=raw.index)
    bad_cols = []
    for c in cols:
        s = raw[c].str.strip()
        num = pd.to_numeric(s, errors="coerce")
        non_numeric = num.isna() & s.notna() & (s != "") & (s.str.lower() != "nan")
        if c in ic["required_columns"] and non_numeric.mean() > ic["max_non_numeric_fraction"]:
            bad_cols.append(c)
        df[c] = num.where(np.isfinite(num))             # ±inf → NaN
    if bad_cols:
        return None, rep.reject(NON_NUMERIC, f"nilai non-numerik (kemungkinan di-save ulang Excel) di {bad_cols}")

    # ------------------------------------------------ waktu
    nan_t = df["ms_today"].isna()
    rep.rows_nan_time = int(nan_t.sum())
    df = df[~nan_t].reset_index(drop=True)
    if len(df) < 2:
        return None, rep.reject(NO_TIME, "timestamp ms_today kosong/kurang dari 2 baris")
    tb = build_timebase(df["ms_today"].to_numpy(float), tc["max_vesc_gap_s"], tc["session_gap_s"],
                        tc["midnight_window_s"])
    rep.rows_dup_time = int(tb.dup.sum())
    keep_rows = ~tb.dup
    df = df[keep_rows].reset_index(drop=True)
    t, session, brk = tb.t[keep_rows], tb.session[keep_rows], tb.brk[keep_rows]
    rep.n_midnight_rollovers, rep.n_clock_resets = tb.rollovers, tb.resets
    rep.n_vesc_gaps, rep.vesc_gap_s = tb.gaps, round(tb.gap_s, 3)
    rep.n_sessions = int(session.max()) + 1
    df["t_s"], df["session_id"] = t, session
    rep.time_total_s = float(sum(t[session == s].max() - t[session == s].min() for s in np.unique(session)))

    dt = np.r_[0.0, np.diff(t)]
    same_sess = np.r_[False, session[1:] == session[:-1]]
    vesc_int = same_sess & ~brk & (dt > 0) & (dt <= tc["max_vesc_gap_s"])

    # validitas sinyal VESC per baris (non-finite / di luar batas fisik)
    pb = ic["physical_bounds"]
    row_sig = np.ones(len(df), bool)
    for c in VESC_SIGNAL_COLUMNS:
        x = df[c].to_numpy(float)
        ok = np.isfinite(x)
        if c in pb:
            ok &= (x >= pb[c][0]) & (x <= pb[c][1])
        row_sig &= ok
    rep.rows_invalid_signal = int((~row_sig).sum())
    vesc_ok = vesc_int & row_sig & np.r_[False, row_sig[:-1]]

    # ------------------------------------------------ energi (interval VESC valid)
    P = (df["input_voltage"] * df["current_in"]).to_numpy(float)
    P0 = np.r_[0.0, P[:-1]]
    dt_v = np.where(vesc_ok, dt, 0.0)
    pos = (np.maximum(P0, 0) + np.maximum(P, 0)) / 2
    neg = (np.maximum(-P0, 0) + np.maximum(-P, 0)) / 2
    rep.wh_out_valid = float(np.nansum(pos * dt_v) / 3600.0)
    rep.wh_regen_valid = float(np.nansum(neg * dt_v) / 3600.0)

    wh = df["watt_hours_used"].to_numpy(float)
    dwh = np.r_[0.0, np.diff(wh)]
    fin = np.isfinite(dwh)
    rep.n_counter_resets = int((same_sess & fin & (dwh < 0)).sum())
    inc = same_sess & fin & (dwh >= 0)
    rep.wh_counter_session = float(dwh[inc].sum())
    rep.wh_counter_valid = float(dwh[inc & vesc_ok].sum())
    if "watt_hours_charged" in df:
        dwhc = np.r_[0.0, np.diff(df["watt_hours_charged"].to_numpy(float))]
        m = vesc_ok & np.isfinite(dwhc) & (dwhc >= 0)
        rep.wh_charged_counter_valid = float(dwhc[m].sum())

    if not np.isfinite(rep.wh_counter_valid) or rep.wh_counter_valid < ic["min_energy_wh"]:
        return None, rep.reject(NO_ENERGY, f"energi terpakai ~0 ({rep.wh_counter_valid:.2f} Wh) — bukan run")
    rep.energy_rel_diff = abs(rep.wh_counter_valid - rep.wh_out_valid) / rep.wh_counter_valid
    if rep.energy_rel_diff > ic["energy_consistency_tol"]:
        return None, rep.reject(ENERGY_INCONSISTENT,
                                f"ΔWh VESC {rep.wh_counter_valid:.1f} ≠ ∫V·I dt {rep.wh_out_valid:.1f} "
                                f"(selisih {rep.energy_rel_diff:.0%})")

    # ------------------------------------------------ GPS
    hacc = df["gnss_hAcc"].to_numpy(float) if "gnss_hAcc" in df else None
    if hacc is not None:
        hacc = np.where(hacc > 0, hacc, np.nan)         # 0 = tidak dilaporkan
    g = validate_gps(t, session, df["gnss_posTime"].to_numpy(float), df["gnss_gVel"].to_numpy(float),
                     df["gnss_lat"].to_numpy(float), df["gnss_lon"].to_numpy(float), hacc, gc)
    rep.n_fix_candidates, rep.n_fixes_used = g.n_candidates, g.n_used
    rep.fix_reject_counts = g.rejected
    rep.n_fixes_rejected = int(sum(v for k, v in g.rejected.items() if k != "no_fix_postime"))
    rep.n_gps_segments = g.n_segments
    rep.gps_bridged_s, rep.gps_covered_s = round(g.bridged_s, 3), round(g.covered_s, 3)
    df["speed_mps"], df["accel_mps2"], df["gps_fix"], df["gps_seg"] = g.speed, g.accel, g.is_fix, g.seg
    df["power_in_w"] = P

    gps_frac = g.covered_s / rep.time_total_s if rep.time_total_s > 0 else 0.0
    if gps_frac < ic["min_gps_valid_fraction"]:
        return None, rep.reject(GPS_INSUFFICIENT, f"GPS valid hanya {gps_frac:.0%} waktu sesi "
                                                  f"({g.n_used} fix dipakai, ditolak {g.rejected})")

    # ------------------------------------------------ interval pembanding (VESC + GPS)
    seg = g.seg
    gps_int = np.r_[False, (seg[1:] == seg[:-1]) & (seg[1:] >= 0)]
    cmp_ok = vesc_ok & gps_int
    v = np.nan_to_num(g.speed)
    v_mid = (np.r_[0.0, v[:-1]] + v) / 2
    dt_c = np.where(cmp_ok, dt, 0.0)
    rep.time_comparable_s = float(dt_c.sum())
    rep.distance_m = float((v_mid * dt_c).sum())
    rep.wh_comparable = float(np.where(cmp_ok, (P0 + P) / 2 * dt, 0.0).sum() / 3600.0)   # NaN×0 dihindari
    rep.coverage = rep.time_comparable_s / rep.time_total_s if rep.time_total_s > 0 else 0.0
    rep.missing_s = max(rep.time_total_s - rep.time_comparable_s, 0.0)
    moving_int = cmp_ok & (v_mid >= ic["moving_speed_mps"])
    rep.moving_s = float(dt[moving_int].sum())

    # fase per baris (hanya bila kecepatan GPS valid)
    has_v = np.isfinite(g.speed)
    cur = df["current_in"].to_numpy(float)
    phase = np.where(~has_v, "nogps",
             np.where(g.speed < ic["moving_speed_mps"], "stop",
             np.where(cur > ic["drive_current_min_a"], "drive",
             np.where(np.abs(cur) < ic["coast_current_max_a"], "coast", "other"))))
    df["phase"] = phase

    if rep.moving_s < ic["min_moving_seconds"]:
        return None, rep.reject(NOT_MOVING, f"bergerak (dengan GPS valid) hanya {rep.moving_s:.0f} s")

    if rep.distance_m > 10.0 and np.isfinite(rep.wh_comparable):
        rep.wh_per_km = rep.wh_comparable / (rep.distance_m / 1000.0)
        if rep.wh_per_km > 0:
            rep.km_per_kwh = 1000.0 / rep.wh_per_km
    rep.avg_moving_speed_mps = rep.distance_m / rep.moving_s if rep.moving_s > 0 else float("nan")
    prev_phase = np.concatenate([["x"], phase[:-1]])
    coast_int = moving_int & (prev_phase == "coast") & (phase == "coast")
    rep.coast_fraction = float(dt[coast_int].sum() / rep.moving_s) if rep.moving_s > 0 else float("nan")

    # ------------------------------------------------ baris untuk fitting
    acc = g.accel
    lo_a, hi_a = pb["accel_mps2"]
    lo_v, hi_v = pb["speed_mps"]
    with np.errstate(invalid="ignore"):
        row_fit = row_sig & has_v & (acc >= lo_a) & (acc <= hi_a) & (g.speed >= lo_v) & (g.speed <= hi_v)
    int_fit = cmp_ok & row_fit & np.r_[False, row_fit[:-1]]
    df["interval_ok"] = int_fit
    df["dt_s"] = np.where(int_fit, dt, 0.0)
    df["block_id"] = np.cumsum(~int_fit)
    df = df[row_fit].reset_index(drop=True)

    drv = (df["phase"] == "drive") & (df["speed_mps"] > 2)
    if drv.any():
        rep.erpm_per_mps = float((df.loc[drv, "erpm"] / df.loc[drv, "speed_mps"]).median())
    mv = df[df["phase"] != "stop"]
    rep.track_id = assign_track(float(mv["gnss_lat"].median()), float(mv["gnss_lon"].median()), known_tracks)
    rep.drivetrain_id = assign_drivetrain(rep.erpm_per_mps, cfg.get("drivetrains"))
    df.insert(0, "drivetrain_id", rep.drivetrain_id)
    df.insert(0, "track_id", rep.track_id)
    df.insert(0, "run_id", rep.run_id)
    rep.fit_ok = True

    # ------------------------------------------------ layak dibandingkan?
    cc = ic["comparison"]
    rej_frac = rep.n_fixes_rejected / max(rep.n_fix_candidates, 1)
    why = []
    if rep.coverage < cc["min_coverage"]:
        why.append(f"coverage {rep.coverage:.0%} < {cc['min_coverage']:.0%}")
    if rep.distance_m < cc["min_distance_m"]:
        why.append(f"jarak {rep.distance_m:.0f} m < {cc['min_distance_m']:.0f} m")
    if rej_frac > cc["max_rejected_fix_fraction"]:
        why.append(f"fix GPS ditolak {rej_frac:.1%} > {cc['max_rejected_fix_fraction']:.0%}")
    if not (np.isfinite(rep.wh_per_km) and rep.wh_per_km > 0):
        why.append("Wh/km tidak terdefinisi")
    if rep.n_clock_resets:
        why.append(f"{rep.n_clock_resets} reset jam alat (durasi antar-sesi tak diketahui)")
    rep.comparable = not why
    rep.comparable_reasons = why
    return df, rep


def _fingerprint(df: pd.DataFrame) -> set:
    return set(zip(df["ms_today"].round().astype(np.int64), df["watt_hours_used"].round(4)))


def build_dataset(cfg: dict[str, Any], raw_dir: Path,
                  known_tracks: dict[str, dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Proses semua CSV di raw_dir. Return (dataset bersih, laporan per-file)."""
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Tidak ada CSV di {raw_dir}")
    md5 = {p: file_md5(p) for p in files}

    # run_id unik: dua NAMA berbeda yang dinormalisasi sama (isi berbeda) diberi akhiran hash isi,
    # supaya dua sesi tidak tergabung diam-diam menjadi satu run.
    by_id: dict[str, set[str]] = {}
    for p in files:
        by_id.setdefault(make_run_id(p.name), set()).add(md5[p])
    run_ids = {p: make_run_id(p.name) + (f"__{md5[p][:6]}" if len(by_id[make_run_id(p.name)]) > 1 else "")
               for p in files}

    seen: dict[str, str] = {}
    fps: list[tuple[str, set]] = []
    frames, reports = [], []
    for p in files:
        h = md5[p]
        if h in seen:
            reports.append(FileReport(file=p.name, md5=h, status="duplicate", duplicate_of=seen[h],
                                      run_id=run_ids[p], reason_codes=[DUPLICATE],
                                      reasons=[f"isi identik dengan {seen[h]}"]))
            continue
        seen[h] = p.name
        try:
            df, rep = process_file(p, cfg, known_tracks, run_id=run_ids[p])
        except Exception as e:  # file rusak tak terduga → tolak, jangan hentikan pipeline
            df, rep = None, FileReport(file=p.name, run_id=run_ids[p]).reject(PARSE_ERROR, f"error parse: {e!r}")
        rep.md5 = h
        if df is not None:
            fp = _fingerprint(df)
            for other, ofp in fps:                         # sesi sama yang diekspor dua kali (sebagian)
                ov = len(fp & ofp) / max(min(len(fp), len(ofp)), 1)
                if ov > 0.5:
                    rep.status, rep.duplicate_of, rep.fit_ok, rep.comparable = "duplicate", other, False, False
                    rep.reason_codes.append(OVERLAP)
                    rep.reasons.append(f"{ov:.0%} baris sama dengan {other} (sesi terfragmentasi/diekspor ulang)")
                    df = None
                    break
            if df is not None:
                fps.append((p.name, fp))
        reports.append(rep)
        if df is not None:
            frames.append(df)
    report = pd.DataFrame([r.to_row() for r in reports])
    if not frames:
        raise RuntimeError("Semua file ditolak quality gate:\n" + report[["file", "reasons"]].to_string())
    data = pd.concat(frames, ignore_index=True)
    return data, report


def reason_counts(report: pd.DataFrame) -> dict[str, int]:
    """Hitungan kode alasan penolakan + jumlah run lolos fitting / layak dibandingkan."""
    out: dict[str, int] = {}
    for codes in report.get("reason_codes", pd.Series(dtype=str)).fillna(""):
        for c in filter(None, str(codes).split(";")):
            out[c] = out.get(c, 0) + 1
    ok = report[report["status"] == "ok"]
    out["OK_FIT"] = int(len(ok))
    out["OK_COMPARABLE"] = int(ok["comparable"].astype(bool).sum()) if len(ok) else 0
    return out
