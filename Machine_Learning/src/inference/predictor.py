"""Predictor live — kontrak API v2 (lihat docs/INTEGRATION.md).

Dua keluaran yang validitasnya TERPISAH:
1. recommendation : saran pulse-and-glide dari kecepatan GPS + strategi aktif (BURN / COAST / HOLD),
                    atau status UNAVAILABLE + kode alasan bila syarat apa pun tidak terpenuhi.
2. current        : prediksi arus (model motor_current) bila fitur lengkap; anomali residual hanya
                    dievaluasi bila prediksi valid, input dalam rentang latih, dan ambang dari VALIDATION ada.

Sistem HANYA memberi saran ke driver. Tidak ada perintah throttle/duty/arus/CAN/UART ke VESC.

Aturan keamanan rekomendasi:
- Kecepatan kanonis: gps_speed_mps. Alias wajib bersatuan & bersumber eksplisit; kecepatan roda VESC
  (speed_meters_per_sec / speed_source != gps) TIDAK PERNAH dipakai sebagai pengganti GPS.
- Mode live: gps_valid wajib true, timestamp_ms wajib & segar. Mode replay/demo tidak dicek terhadap jam dinding.
- Strategi harus schema v2, status OK, active, constraint_ok, cocok dengan physics.json saat ini, cocok dengan
  konfigurasi lintasan/drivetrain, dan bukan SINTETIS (untuk live). File dimuat ulang bila berubah.
- HOLD hanya bila ada aksi sebelumnya yang sah pada sesi yang sama. Sampel tidak valid / sesi berganti /
  jeda panjang → state dihapus.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np

from src.config import load_yaml, path
from src.io_utils import sha256_file

CONTRACT_VERSION = "2"
STRATEGY_SCHEMA = "2"
OK, UNAVAILABLE = "OK", "UNAVAILABLE"
MODES = ("live", "replay", "demo")
SPEED_UNITS = {"mps": 1.0, "m/s": 1.0, "kmh": 1 / 3.6, "km/h": 1 / 3.6, "knot": 0.514444, "knots": 0.514444,
               "kn": 0.514444}
FEATURE_ALIASES = {"duty": "duty_cycle", "voltage": "input_voltage", "rpm": "erpm"}

MESSAGES = {
    "STRATEGY_MISSING": "strategi belum ada (jalankan python main.py optimize)",
    "STRATEGY_UNREADABLE": "file strategi rusak",
    "STRATEGY_SCHEMA_MISMATCH": "versi file strategi tidak cocok — jalankan ulang optimize",
    "STRATEGY_NOT_OK": "optimasi terakhir tidak menghasilkan strategi layak",
    "STRATEGY_INACTIVE": "strategi tidak diaktifkan (mis. fallback parameter gabungan)",
    "STRATEGY_INVALID": "isi strategi tidak valid",
    "STRATEGY_PHYSICS_MISMATCH": "strategi dibuat dari model fisika lain — jalankan ulang optimize",
    "PHYSICS_ARTIFACT_MISSING": "physics.json tidak ada — strategi tak bisa diverifikasi",
    "STRATEGY_CONFIG_MISMATCH": "strategi untuk lintasan/drivetrain lain dari konfigurasi saat ini",
    "VEHICLE_CONFIG_MISMATCH": "konfigurasi kendaraan di payload berbeda dari strategi",
    "SYNTHETIC_STRATEGY_NOT_FOR_LIVE": "strategi dari data SINTETIS tidak boleh dipakai live",
    "NO_GPS_SPEED": "tidak ada kecepatan GPS",
    "NON_GPS_SPEED_REJECTED": "kecepatan non-GPS (VESC/roda) tidak dipakai untuk saran",
    "GPS_VALIDITY_UNKNOWN": "status fix GPS tidak dikirim",
    "GPS_INVALID": "GPS tidak valid",
    "GPS_LOW_SATS": "satelit GPS kurang",
    "TIMESTAMP_MISSING": "timestamp sampel tidak dikirim (wajib di mode live)",
    "STALE_DATA": "data GPS kedaluwarsa",
    "FUTURE_TIMESTAMP": "timestamp sampel di masa depan (jam tidak sinkron)",
    "HYSTERESIS_NOT_INITIALIZED": "kecepatan di dalam pita dan belum ada aksi sebelumnya — tunggu melewati ambang",
}


class SchemaError(ValueError):
    """Payload melanggar skema → HTTP 400."""


def _number(body: dict, key: str, lo: float | None = None, hi: float | None = None,
            integer: bool = False) -> float | None:
    if key not in body or body[key] is None:
        return None
    v = body[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SchemaError(f"{key}: harus angka (dapat {type(v).__name__})")
    f = float(v)
    if not math.isfinite(f):
        raise SchemaError(f"{key}: NaN/Infinity tidak diterima")
    if integer and f != int(f):
        raise SchemaError(f"{key}: harus bilangan bulat")
    if lo is not None and f < lo:
        raise SchemaError(f"{key}: {f} < minimum {lo}")
    if hi is not None and f > hi:
        raise SchemaError(f"{key}: {f} > maksimum {hi}")
    return f


def _bool(body: dict, key: str) -> bool | None:
    if key not in body or body[key] is None:
        return None
    if not isinstance(body[key], bool):
        raise SchemaError(f"{key}: harus boolean true/false")
    return body[key]


def _str(body: dict, key: str, maxlen: int = 128, choices: tuple | None = None) -> str | None:
    if key not in body or body[key] is None:
        return None
    v = body[key]
    if not isinstance(v, str) or not v or len(v) > maxlen:
        raise SchemaError(f"{key}: harus string 1..{maxlen} karakter")
    if choices is not None and v not in choices:
        raise SchemaError(f"{key}: harus salah satu dari {list(choices)}")
    return v


# ---------------------------------------------------------------- strategi
class StrategyStore:
    """Memuat & memvalidasi reports/strategy.json; dimuat ulang otomatis bila file berubah."""

    def __init__(self, strategy_file: Path, physics_file: Path, expected: dict[str, Any]):
        self.f, self.physics_file, self.expected = Path(strategy_file), Path(physics_file), expected
        self._lock = threading.Lock()
        self._sig: tuple | None = None
        self._state: tuple[dict | None, list[str], dict[str, Any]] = (None, ["STRATEGY_MISSING"], {})

    def _signature(self):
        sig = []
        for f in (self.f, self.physics_file):
            try:
                st = f.stat()
                sig.append((st.st_mtime_ns, st.st_size))
            except FileNotFoundError:
                sig.append(None)
        return tuple(sig)

    def get(self) -> tuple[dict | None, list[str], dict[str, Any]]:
        with self._lock:
            sig = self._signature()
            if sig != self._sig:
                self._state = self._load()
                self._sig = sig
            return self._state

    def _load(self):
        if not self.f.exists():
            return None, ["STRATEGY_MISSING"], {"file": str(self.f)}
        try:
            d = json.loads(self.f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None, ["STRATEGY_UNREADABLE"], {"file": str(self.f)}
        info = {"file": str(self.f), "status": d.get("status"), "active": d.get("active"),
                "strategy_id": d.get("strategy_id"), "synthetic": bool(d.get("synthetic", False)),
                "track": d.get("track"), "created_utc": d.get("created_utc"),
                "rules_verified": d.get("rules_verified", False), "schema_version": d.get("schema_version"),
                "status_detail": d.get("status_detail")}
        if str(d.get("schema_version")) != STRATEGY_SCHEMA:
            return None, ["STRATEGY_SCHEMA_MISMATCH"], info
        if d.get("status") != "OK":
            return None, ["STRATEGY_NOT_OK"], info
        if not d.get("active"):
            return None, ["STRATEGY_INACTIVE"], info
        b = d.get("best")
        try:
            assert isinstance(b, dict) and b.get("constraint_ok") is True
            vals = [float(b[k]) for k in ("v_low_mps", "v_high_mps", "burn_current_a", "burn_power_w")]
            assert all(math.isfinite(v) and v > 0 for v in vals) and vals[0] < vals[1]
        except (AssertionError, KeyError, TypeError, ValueError):
            return None, ["STRATEGY_INVALID"], info
        phys = sha256_file(self.physics_file)
        if phys is None:
            return None, ["PHYSICS_ARTIFACT_MISSING"], info
        if (d.get("provenance") or {}).get("physics_sha256") != phys:
            return None, ["STRATEGY_PHYSICS_MISMATCH"], info
        t = d.get("track") or {}
        for k in ("physics_track", "drivetrain"):
            if self.expected.get(k) is not None and t.get(k) != self.expected[k]:
                return None, ["STRATEGY_CONFIG_MISMATCH"], info
        return b, [], info


# ---------------------------------------------------------------- histeresis
class SessionStore:
    """State aksi sebelumnya per kendaraan. Satu sesi aktif per kendaraan; kendaraan saling terisolasi."""

    def __init__(self, max_sessions: int = 256):
        self._d: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.max = max_sessions

    def previous(self, vehicle: str, session: str, t: float, reset_after_s: float) -> str | None:
        with self._lock:
            s = self._d.get(vehicle)
            if s is None:
                return None
            if s["session"] != session or t - s["t"] > reset_after_s or t < s["t"] - 1e-6:
                del self._d[vehicle]                     # sesi berganti / jeda panjang / waktu mundur
                return None
            return s["action"]

    def set(self, vehicle: str, session: str, action: str, t: float) -> None:
        with self._lock:
            self._d[vehicle] = {"session": session, "action": action, "t": t}
            self._d.move_to_end(vehicle)
            while len(self._d) > self.max:
                self._d.popitem(last=False)

    def clear(self, vehicle: str) -> None:
        with self._lock:
            self._d.pop(vehicle, None)


# ---------------------------------------------------------------- predictor
class Predictor:
    def __init__(self, cfg: dict[str, Any], now_fn: Callable[[], float] = time.time,
                 track_cfg: dict[str, Any] | None = None):
        self.cfg, self.now = cfg, now_fn
        self.inf = cfg["inference"]
        self.n_requests = 0
        self.model, self.meta, self.model_reason = None, None, None
        self.features: list[str] = []
        self.targets: list[str] = []
        self.ranges: dict[str, Any] = {}
        self.anomaly_threshold: dict[str, float] | None = None
        self._load_model(path(cfg, "artifacts_dir") / "motor_current")
        tc = track_cfg if track_cfg is not None else load_yaml("track.yaml")
        self.expected = {"physics_track": tc["track"].get("physics_track"), "drivetrain": tc["track"].get("drivetrain")}
        self.strategies = StrategyStore(path(cfg, "reports_dir") / "strategy.json",
                                        path(cfg, "artifacts_dir") / "physics.json", self.expected)
        self.sessions = SessionStore(self.inf.get("max_sessions", 256))

    # ---- model arus (opsional) ----
    def _load_model(self, art: Path) -> None:
        if not (art / "model.joblib").exists() or not (art / "metadata.json").exists():
            self.model_reason = f"MODEL_NOT_FOUND: {art} belum ada — jalankan `python main.py train`"
            return
        try:
            self.model = joblib.load(art / "model.joblib")
            self.meta = json.loads((art / "metadata.json").read_text(encoding="utf-8"))
        except Exception as e:  # versi sklearn beda, file rusak, dsb.
            self.model, self.model_reason = None, f"MODEL_LOAD_ERROR: {e!r} — latih ulang dengan `python main.py train`"
            return
        self.features, self.targets = self.meta["features"], self.meta["targets"]
        self.ranges = self.meta["feature_ranges_train"]
        an = self.meta.get("anomaly") or {}
        self.anomaly_threshold = an.get("threshold")       # dari VALIDATION; None = tidak bisa dievaluasi
        # warmup: request pertama tanpa ini ~1.8 s, padahal server.js timeout 300 ms
        mid = [(self.ranges[f]["p01"] + self.ranges[f]["p99"]) / 2 for f in self.features]
        self.model.predict(np.array([mid]))

    # ---- parsing ----
    def _parse(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise SchemaError("sampel harus JSON object")
        p: dict[str, Any] = {
            "mode": _str(body, "mode", choices=MODES) or "live",
            "vehicle_id": _str(body, "vehicle_id") or "default",
            "session_id": _str(body, "session_id"),
            "previous_action": _str(body, "previous_action", choices=("BURN", "COAST")),
            "timestamp_ms": _number(body, "timestamp_ms", lo=0),
            "gps_valid": _bool(body, "gps_valid"),
            "gps_sats": _number(body, "gps_sats", lo=0, integer=True),
            "drivetrain_id": _str(body, "drivetrain_id"),
            "track_id": _str(body, "track_id"),
        }
        vmax = self.inf.get("max_speed_mps", 60.0)
        speeds: list[tuple[str, float]] = []
        for key, factor in (("gps_speed_mps", 1.0), ("gps_speed_kmh", 1 / 3.6), ("gps_speed_knots", 0.514444)):
            v = _number(body, key, lo=0)
            if v is not None:
                speeds.append((key, v * factor))
        p["non_gps_speed"] = False
        if "speed" in body and body["speed"] is not None:
            v = _number(body, "speed", lo=0)
            unit = _str(body, "speed_unit")
            if unit is None:
                raise SchemaError("speed tanpa speed_unit ambigu — kirim gps_speed_mps atau speed_unit (mps|kmh|knot)")
            if unit not in SPEED_UNITS:
                raise SchemaError(f"speed_unit tidak dikenal: {unit!r} (mps|kmh|knot)")
            src = _str(body, "speed_source", choices=("gps", "vesc", "wheel", "ekf"))
            if src is None:
                raise SchemaError("speed_source wajib (gps|vesc|wheel|ekf) bila memakai field speed")
            if src == "gps":
                speeds.append((f"speed[{unit}]", v * SPEED_UNITS[unit]))
            else:
                p["non_gps_speed"] = True
        if "speed_meters_per_sec" in body and body["speed_meters_per_sec"] is not None:
            _number(body, "speed_meters_per_sec")           # divalidasi tipe, TIDAK dipakai (roda VESC)
            p["non_gps_speed"] = True
        for k, v in speeds:
            if v > vmax:
                raise SchemaError(f"{k}: {v:.2f} m/s > batas {vmax} m/s")
        if len(speeds) > 1:
            vals = [v for _, v in speeds]
            if max(vals) - min(vals) > self.inf.get("speed_conflict_tol_mps", 0.1):
                raise SchemaError(f"field kecepatan bertentangan: {speeds}")
        p["speed"] = speeds[0][1] if speeds else None

        data = {FEATURE_ALIASES.get(k, k): v for k, v in body.items()}
        names = set(self.features) | {"duty_cycle", "input_voltage", "erpm"}
        p["features"] = {f: _number(data, f) for f in names if f in data}
        p["measured"] = {t: _number(data, t) for t in ("current_in", "current_motor") if t in data}
        if p["speed"] is None and not p["non_gps_speed"] and not any(v is not None for v in p["features"].values()) \
                and not any(v is not None for v in p["measured"].values()):
            raise SchemaError("butuh gps_speed_mps (rekomendasi) dan/atau duty_cycle, input_voltage, erpm (prediksi arus)")
        return p

    # ---- rekomendasi ----
    def _recommend(self, p: dict[str, Any]) -> dict[str, Any]:
        best, reasons, sinfo = self.strategies.get()
        reasons = list(reasons)
        if p["mode"] == "live" and sinfo.get("synthetic"):
            reasons.append("SYNTHETIC_STRATEGY_NOT_FOR_LIVE")
        for k, ek in (("drivetrain_id", "drivetrain"), ("track_id", "physics_track")):
            if p[k] is not None and p[k] != self.expected.get(ek):
                reasons.append("VEHICLE_CONFIG_MISMATCH")
        if p["speed"] is None:
            reasons.append("NON_GPS_SPEED_REJECTED" if p["non_gps_speed"] else "NO_GPS_SPEED")
        if p["gps_valid"] is None:
            reasons.append("GPS_VALIDITY_UNKNOWN")
        elif not p["gps_valid"]:
            reasons.append("GPS_INVALID")
        lc = self.inf.get("live", {})
        if p["gps_sats"] is not None and p["gps_sats"] < lc.get("min_gps_sats", 4):
            reasons.append("GPS_LOW_SATS")
        now = self.now()
        ts = p["timestamp_ms"] / 1000.0 if p["timestamp_ms"] is not None else None
        if p["mode"] == "live":
            if ts is None:
                reasons.append("TIMESTAMP_MISSING")
            else:
                age = now - ts
                if age > lc.get("max_sample_age_s", 2.0):
                    reasons.append("STALE_DATA")
                elif age < -lc.get("max_future_skew_s", 0.5):
                    reasons.append("FUTURE_TIMESTAMP")
        t_sample = ts if ts is not None else now

        rec: dict[str, Any] = {"status": UNAVAILABLE, "action": None, "effective_action": None, "hold_action": None,
                               "mode": p["mode"], "session_id": p["session_id"], "vehicle_id": p["vehicle_id"],
                               "gps_speed_mps": p["speed"], "strategy_id": sinfo.get("strategy_id"),
                               "synthetic": sinfo.get("synthetic", False)}
        if best is not None:
            rec |= {"v_low_mps": best["v_low_mps"], "v_high_mps": best["v_high_mps"],
                    "v_low_kmh": best["v_low_kmh"], "v_high_kmh": best["v_high_kmh"],
                    "burn_current_a": best["burn_current_a"], "burn_power_w": best["burn_power_w"],
                    "basis": "strategi GA di model fisika — PREDIKSI, belum diverifikasi di kendaraan"}
        reasons = list(dict.fromkeys(reasons))
        if reasons:
            self.sessions.clear(p["vehicle_id"])
            return rec | {"reasons": reasons, "messages": [MESSAGES.get(r, r) for r in reasons]}

        prev = None
        if p["session_id"]:
            prev = self.sessions.previous(p["vehicle_id"], p["session_id"], t_sample,
                                          self.inf.get("hysteresis_reset_after_s", 3.0))
        elif p["previous_action"]:
            prev = p["previous_action"]                       # state dipegang klien (kontrak terdokumentasi)
        v = p["speed"]
        if v <= best["v_low_mps"]:
            action, eff = "BURN", "BURN"
        elif v >= best["v_high_mps"]:
            action, eff = "COAST", "COAST"
        elif prev:
            action, eff = "HOLD", prev
        else:
            r = ["HYSTERESIS_NOT_INITIALIZED"]
            return rec | {"reasons": r, "messages": [MESSAGES[r[0]]]}
        if p["session_id"]:
            self.sessions.set(p["vehicle_id"], p["session_id"], eff, t_sample)
        return rec | {"status": OK, "action": action, "effective_action": eff,
                      "hold_action": prev if action == "HOLD" else None, "reasons": [], "messages": []}

    # ---- prediksi arus ----
    def _current(self, p: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        cur: dict[str, Any] = {"status": UNAVAILABLE, "reasons": [], "current_in_amps": None,
                               "current_motor_amps": None, "power_in_watts": None,
                               "input_validity_score": None, "out_of_range_features": []}
        an: dict[str, Any] = {"status": "NOT_EVALUABLE", "detected": None, "reasons": [], "residuals": {}}
        if self.model is None:
            cur["reasons"].append(self.model_reason)
        else:
            missing = [f for f in self.features if p["features"].get(f) is None]
            if missing:
                cur["reasons"].append(f"MISSING_FEATURES: {missing}")
        if cur["reasons"]:
            an["reasons"].append("CURRENT_PREDICTION_UNAVAILABLE")
            return cur, an
        x = {f: p["features"][f] for f in self.features}
        y = self.model.predict(np.array([[x[f] for f in self.features]]))[0]
        pred = dict(zip(self.targets, map(float, y)))
        out = [f for f in self.features if not (self.ranges[f]["p01"] <= x[f] <= self.ranges[f]["p99"])]
        cur |= {"status": OK, "current_in_amps": round(pred["current_in"], 3),
                "current_motor_amps": round(pred["current_motor"], 3),
                "power_in_watts": round(pred["current_in"] * x["input_voltage"], 1),
                "input_validity_score": round(1.0 - len(out) / len(self.features), 3),
                "out_of_range_features": out}
        measured = {t: v for t, v in p["measured"].items() if v is not None and t in pred}
        if not measured:
            an["reasons"].append("NO_MEASURED_CURRENT")
            return cur, an
        an["residuals"] = {t: round(v - pred[t], 3) for t, v in measured.items()}
        if self.anomaly_threshold is None:
            an["reasons"].append("NO_VALIDATION_THRESHOLD")
        elif out:
            an["reasons"].append("INPUT_OUT_OF_TRAINING_RANGE")
        else:
            an |= {"status": "EVALUATED", "threshold": {t: self.anomaly_threshold[t] for t in measured},
                   "detected": any(abs(r) > self.anomaly_threshold[t] for t, r in an["residuals"].items())}
        return cur, an

    def predict(self, payload: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        p = self._parse(payload)
        rec = self._recommend(p)
        cur, an = self._current(p)
        res = {
            "contract_version": CONTRACT_VERSION,
            "recommendation": rec,
            "current": cur,
            "anomaly": an,
            # --- field datar lama (DEPRECATED, dipertahankan untuk klien v1) ---
            "current_in_amps": cur["current_in_amps"], "current_motor_amps": cur["current_motor_amps"],
            "power_in_watts": cur["power_in_watts"], "input_validity_score": cur["input_validity_score"],
            "out_of_range_features": cur["out_of_range_features"], "degraded": bool(cur["out_of_range_features"]),
        }
        if an["residuals"]:
            res["residuals"] = {t: {"residual": r, "anomaly": (abs(r) > self.anomaly_threshold[t])
                                    if an["status"] == "EVALUATED" else None}
                                for t, r in an["residuals"].items()}
        res["inference_time_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        self.n_requests += 1
        return res

    # ---- status ----
    def health(self) -> dict[str, Any]:
        best, reasons, sinfo = self.strategies.get()
        limited = []
        if self.model is None:
            limited.append(self.model_reason)
        if reasons:
            limited += [f"strategy: {r} — {MESSAGES.get(r, r)}" for r in reasons]
        m = self.meta or {}
        return {
            "status": "ok" if not limited else "limited", "contract_version": CONTRACT_VERSION,
            "limited_reasons": limited, "requests": self.n_requests,
            "current_model": {"loaded": self.model is not None, "chosen_model": m.get("chosen_model"),
                              "created_utc": m.get("created_utc"), "dataset_md5": m.get("dataset_md5"),
                              "synthetic": m.get("synthetic", False),
                              "anomaly_threshold_source": (m.get("anomaly") or {}).get("method"),
                              "reason": self.model_reason},
            "strategy": sinfo | {"usable": best is not None, "reasons": reasons},
            "configured": self.expected,
            "advisory_only": True,
        }

    def info(self) -> dict[str, Any]:
        h = self.health()
        m = self.meta or {}
        best, _, _ = self.strategies.get()
        return h | {"features": self.features, "targets": self.targets,
                    "feature_ranges_train": self.ranges, "anomaly": m.get("anomaly"),
                    "test_metrics": (m.get("metrics", {}).get(m.get("chosen_model"), {}) or {}).get("test"),
                    "selection": m.get("selection"), "runs": m.get("runs"), "versions": m.get("versions"),
                    "strategy_best": best}
