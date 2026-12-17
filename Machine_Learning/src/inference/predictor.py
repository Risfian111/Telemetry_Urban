"""Predictor live: satu sumber model + scaler (artefak hasil `main.py train`), dipakai server.

Yang dikembalikan:
- prediksi arus (model motor_current) + daya baterai = V × I_in prediksi
- input_validity_score: fraksi fitur yang berada dalam rentang data latih (p1–p99).
  INI BUKAN "confidence" model — hanya menandai input di luar pengalaman model (OOD).
- residual vs arus terukur (jika dikirim) → deteksi anomali (rem nyeret, bearing, sensor).
- rekomendasi pulse-and-glide dari strategi hasil GA (jika reports/strategy.json ada).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import path

INPUT_ALIASES = {"duty": "duty_cycle", "voltage": "input_voltage", "rpm": "erpm",
                 "speed": "speed_meters_per_sec"}


class Predictor:
    def __init__(self, cfg: dict[str, Any]):
        art = path(cfg, "artifacts_dir") / "motor_current"
        if not (art / "model.joblib").exists():
            raise FileNotFoundError(f"Model belum ada di {art} — jalankan `python main.py train`")
        self.model = joblib.load(art / "model.joblib")
        self.meta = json.loads((art / "metadata.json").read_text(encoding="utf-8"))
        self.features: list[str] = self.meta["features"]
        self.targets: list[str] = self.meta["targets"]
        self.ranges = self.meta["feature_ranges_train"]
        chosen = self.meta["metrics"][self.meta["chosen_model"]]["test"]
        # ambang anomali = 3 × MAE test (dari evaluasi nyata, bukan angka karangan)
        self.anomaly_threshold = {t: 3 * chosen[t]["mae"] for t in self.targets}
        self.strategy = self._load_strategy(path(cfg, "reports_dir") / "strategy.json")
        # warmup: request pertama tanpa ini ~1.8 s, padahal server.js timeout 300 ms
        mid = [(self.ranges[f]["p01"] + self.ranges[f]["p99"]) / 2 for f in self.features]
        self.model.predict(np.array([mid]))
        self.n_requests = 0

    @staticmethod
    def _load_strategy(f: Path) -> dict[str, Any] | None:
        if not f.exists():
            return None
        s = json.loads(f.read_text(encoding="utf-8"))
        return s.get("best")

    @staticmethod
    def _num(v: Any, name: str) -> float | None:
        if v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{name}: nilai non-numerik ({v!r})") from e
        if not np.isfinite(f):
            raise ValueError(f"{name}: NaN/inf")
        return f

    def validate(self, x: dict[str, float]) -> tuple[float, list[str]]:
        out = [f for f in self.features if not (self.ranges[f]["p01"] <= x[f] <= self.ranges[f]["p99"])]
        return 1.0 - len(out) / len(self.features), out

    def recommend(self, speed_mps: float | None) -> dict[str, Any] | None:
        s = self.strategy
        if s is None or speed_mps is None:
            return None
        if speed_mps <= s["v_low_mps"]:
            action = "BURN"
        elif speed_mps >= s["v_high_mps"]:
            action = "COAST"
        else:
            action = "HOLD"   # di dalam pita: pertahankan aksi sebelumnya (histeresis di sisi klien)
        return {"action": action, "v_low_mps": s["v_low_mps"], "v_high_mps": s["v_high_mps"],
                "burn_power_w": s["burn_power_w"],
                "burn_current_a": s["burn_current_a_at_nominal_v"],
                "basis": "strategi GA di model fisika — PREDIKSI, belum diverifikasi di kendaraan"}

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        data = {INPUT_ALIASES.get(k, k): v for k, v in payload.items()}
        spd = self._num(data.get("gps_speed_mps", data.get("speed_meters_per_sec")), "speed")
        has_model_inputs = all(data.get(f) is not None for f in self.features)
        if not has_model_inputs and spd is None:
            raise ValueError(f"butuh {self.features} (prediksi arus) dan/atau gps_speed_mps (rekomendasi)")

        res: dict[str, Any] = {"current_in_amps": None, "current_motor_amps": None,
                               "power_in_watts": None, "input_validity_score": None,
                               "out_of_range_features": [], "degraded": False}
        if has_model_inputs:
            x = {f: self._num(data[f], f) for f in self.features}
            y = self.model.predict(np.array([[x[f] for f in self.features]]))[0]
            pred = dict(zip(self.targets, map(float, y)))
            validity, out = self.validate(x)
            res.update({
                "current_in_amps": round(pred["current_in"], 3),
                "current_motor_amps": round(pred["current_motor"], 3),
                "power_in_watts": round(pred["current_in"] * x["input_voltage"], 1),
                "input_validity_score": round(validity, 3),
                "out_of_range_features": out,
                "degraded": bool(out),
            })
            # residual monitoring bila arus terukur ikut dikirim
            resid = {}
            for t in self.targets:
                if data.get(t) is not None:
                    r = self._num(data[t], t) - pred[t]
                    resid[t] = {"residual": round(r, 3),
                                "anomaly": bool(abs(r) > self.anomaly_threshold[t]) and not out}
            if resid:
                res["residuals"] = resid
        res["recommendation"] = self.recommend(spd)
        res["inference_time_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        self.n_requests += 1
        return res

    def info(self) -> dict[str, Any]:
        m = self.meta
        return {"task": m["task"], "chosen_model": m["chosen_model"], "features": m["features"],
                "targets": m["targets"], "feature_ranges_train": m["feature_ranges_train"],
                "test_metrics": m["metrics"][m["chosen_model"]]["test"],
                "anomaly_threshold": self.anomaly_threshold, "dataset_md5": m["dataset_md5"],
                "created_utc": m["created_utc"], "strategy": self.strategy}
