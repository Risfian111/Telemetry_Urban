"""Kontrak API v2 (docs/INTEGRATION.md). Semua dengan artefak mock + jam tetap; tidak ada koneksi kendaraan.

Perubahan dari kontrak v1 (tes lama disesuaikan, bukan dihapus):
- `speed_meters_per_sec` (kecepatan roda VESC) TIDAK lagi menghasilkan rekomendasi → UNAVAILABLE.
- Mode live mewajibkan gps_valid + timestamp_ms segar; `recommendation` selalu ada, dengan `status`.
- Ambang anomali dari VALIDATION (metadata.anomaly), bukan 3 × MAE test.
"""
import hashlib
import json

import joblib
import numpy as np
import pytest

from src.inference.predictor import Predictor
from src.inference.server import create_app
from src.models.registry import LinearModel
from tests.conftest import REF_PHYSICS

NOW = 1_800_000_000.0                         # jam tetap (detik epoch)
NOW_MS = NOW * 1000
FEATS = ["duty_cycle", "input_voltage", "erpm"]


class Env:
    def __init__(self, tmp_path, cfg, track_cfg):
        self.tmp, self.cfg, self.track_cfg = tmp_path, cfg, track_cfg
        cfg["paths"]["artifacts_dir"] = str(tmp_path / "art")
        cfg["paths"]["reports_dir"] = str(tmp_path / "rep")
        (tmp_path / "rep").mkdir()
        (tmp_path / "art").mkdir()
        self.phys = tmp_path / "art" / "physics.json"
        self.phys.write_text(json.dumps(REF_PHYSICS), encoding="utf-8")
        self.clock = [NOW]

    def write_model(self, anomaly=True):
        art = self.tmp / "art" / "motor_current"
        art.mkdir(exist_ok=True)
        rng = np.random.default_rng(0)
        X = np.c_[rng.uniform(0, 0.9, 3000), rng.uniform(55, 60, 3000), rng.uniform(0, 6000, 3000)]
        y = np.c_[15 * X[:, 0], 25 * X[:, 0]]
        joblib.dump(LinearModel().fit(X, y), art / "model.joblib")
        ranges = {f: {"min": float(X[:, i].min()), "max": float(X[:, i].max()),
                      "p01": float(np.quantile(X[:, i], .01)), "p99": float(np.quantile(X[:, i], .99))}
                  for i, f in enumerate(FEATS)}
        mt = {"current_in": {"mae": 0.5}, "current_motor": {"mae": 1.0}}
        meta = {"task": "motor_current", "features": FEATS, "targets": ["current_in", "current_motor"],
                "chosen_model": "linear", "feature_ranges_train": ranges, "dataset_md5": "x",
                "created_utc": "2026-12-17T00:00:00+00:00", "metrics": {"linear": {"test": mt}},
                "anomaly": ({"method": "kuantil 99.5% |residual| VALIDATION",
                             "threshold": {"current_in": 1.5, "current_motor": 3.0}} if anomaly else None)}
        (art / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    def write_strategy(self, best_patch=None, **top):
        sha = hashlib.sha256(self.phys.read_bytes()).hexdigest()
        b = {"v_low_mps": 5.8, "v_high_mps": 7.3, "v_low_kmh": 20.9, "v_high_kmh": 26.3,
             "burn_current_a": 10.3, "burn_power_w": 602.55, "constraint_ok": True} | (best_patch or {})
        d = {"schema_version": "2", "status": "OK", "active": True, "strategy_id": "abc", "synthetic": False,
             "track": {"physics_track": "pocan", "drivetrain": "ratio_3300"},
             "provenance": {"physics_sha256": sha}, "best": b} | top
        (self.tmp / "rep" / "strategy.json").write_text(json.dumps(d), encoding="utf-8")

    def client(self):
        p = Predictor(self.cfg, now_fn=lambda: self.clock[0], track_cfg=self.track_cfg)
        return create_app(self.cfg, p).test_client()


@pytest.fixture
def env(tmp_path, cfg, track_cfg):
    e = Env(tmp_path, cfg, track_cfg)
    e.write_model()
    e.write_strategy()
    return e


@pytest.fixture
def client(env):
    return env.client()


LIVE = {"gps_valid": True, "gps_sats": 9, "timestamp_ms": NOW_MS, "session_id": "s1", "vehicle_id": "urban"}


def rec(client, body):
    r = client.post("/predict", json=body)
    assert r.status_code == 200, r.get_json()
    return r.get_json()["prediction"]["recommendation"]


# ------------------------------------------------------------------ kontrak dasar
def test_predict_contract_v2(client):
    r = client.post("/predict", json=LIVE | {"gps_speed_mps": 5.0, "duty_cycle": 0.5, "input_voltage": 58.0,
                                             "erpm": 3000})
    body = r.get_json()
    assert r.status_code == 200 and body["success"] and body["contract_version"] == "2"
    p = body["prediction"]
    assert p["recommendation"]["status"] == "OK" and p["recommendation"]["action"] == "BURN"
    assert p["recommendation"]["burn_current_a"] == 10.3 and p["recommendation"]["v_high_kmh"] == 26.3
    assert p["current"]["status"] == "OK"
    assert p["current_in_amps"] == pytest.approx(7.5, abs=0.3)                  # field datar lama tetap ada
    assert p["power_in_watts"] == pytest.approx(p["current_in_amps"] * 58.0, rel=1e-3)
    assert p["anomaly"]["status"] == "NOT_EVALUABLE" and "NO_MEASURED_CURRENT" in p["anomaly"]["reasons"]


def test_old_v1_payload_with_vesc_speed_gives_no_recommendation(client):
    """Payload lama server.js (speed_meters_per_sec VESC) → arus tetap diprediksi, saran UNAVAILABLE."""
    p = client.post("/predict", json={"speed_meters_per_sec": 5.0, "duty_cycle": 0.5, "input_voltage": 58.0,
                                      "erpm": 3000}).get_json()["prediction"]
    assert p["recommendation"]["status"] == "UNAVAILABLE" and p["recommendation"]["action"] is None
    assert "NON_GPS_SPEED_REJECTED" in p["recommendation"]["reasons"]
    assert p["current"]["status"] == "OK"


def test_recommendation_without_current_features(client):
    p = client.post("/predict", json=LIVE | {"gps_speed_mps": 8.0, "current_in": 5.0}).get_json()["prediction"]
    assert p["recommendation"]["action"] == "COAST"
    assert p["current"]["status"] == "UNAVAILABLE" and p["current_in_amps"] is None
    assert p["anomaly"]["status"] == "NOT_EVALUABLE" and "residuals" not in p


def test_ood_and_anomaly(client):
    base = LIVE | {"gps_speed_mps": 5.0, "duty_cycle": 0.5, "input_voltage": 58.0, "erpm": 3000}
    p = client.post("/predict", json=base | {"current_in": 20.0}).get_json()["prediction"]
    assert p["anomaly"]["status"] == "EVALUATED" and p["anomaly"]["detected"] is True
    assert p["residuals"]["current_in"]["anomaly"] is True
    p = client.post("/predict", json=base | {"current_in": 7.6}).get_json()["prediction"]
    assert p["anomaly"]["detected"] is False
    p = client.post("/predict", json=base | {"erpm": 26000, "current_in": 20.0}).get_json()["prediction"]
    assert p["degraded"] and "erpm" in p["out_of_range_features"] and p["input_validity_score"] < 1
    assert p["anomaly"]["status"] == "NOT_EVALUABLE"                            # OOD ≠ "tidak ada anomali"
    assert p["residuals"]["current_in"]["anomaly"] is None


def test_anomaly_not_evaluable_without_validation_threshold(env):
    env.write_model(anomaly=False)
    c = env.client()
    p = c.post("/predict", json=LIVE | {"gps_speed_mps": 5.0, "duty_cycle": 0.5, "input_voltage": 58.0,
                                        "erpm": 3000, "current_in": 20.0}).get_json()["prediction"]
    assert p["anomaly"]["status"] == "NOT_EVALUABLE" and "NO_VALIDATION_THRESHOLD" in p["anomaly"]["reasons"]


# ------------------------------------------------------------------ validasi skema (HTTP 400)
@pytest.mark.parametrize("body", [
    LIVE | {"gps_speed_mps": -1},
    LIVE | {"gps_speed_mps": "5"},
    LIVE | {"gps_speed_mps": True},
    LIVE | {"gps_speed_mps": 500},
    LIVE | {"speed": 13},                                         # alias tanpa satuan
    LIVE | {"speed": 13, "speed_unit": "mph", "speed_source": "gps"},
    LIVE | {"speed": 13, "speed_unit": "knot"},                   # tanpa sumber
    LIVE | {"gps_speed_mps": 5.0, "gps_speed_kmh": 30.0},         # bertentangan
    LIVE | {"gps_speed_mps": 5.0, "gps_valid": "true"},
    LIVE | {"gps_speed_mps": 5.0, "mode": "racing"},
    LIVE | {"gps_speed_mps": 5.0, "gps_sats": 4.5},
    {"duty_cycle": "abc", "input_voltage": 58, "erpm": 1},
    {},
])
def test_schema_violations_400(client, body):
    r = client.post("/predict", json=body)
    assert r.status_code == 400 and r.get_json()["success"] is False


@pytest.mark.parametrize("raw", ['{"gps_speed_mps": NaN, "gps_valid": true}',
                                 '{"gps_speed_mps": Infinity, "gps_valid": true}', "x", "[1,2]", "null", '"s"'])
def test_raw_bad_json_400_never_500(client, raw):
    r = client.post("/predict", data=raw, content_type="application/json")
    assert r.status_code == 400


def test_consistent_speed_fields_accepted(client):
    assert rec(client, LIVE | {"gps_speed_mps": 5.0, "gps_speed_kmh": 18.0})["action"] == "BURN"


def test_13_knots_vs_13_mps(client):
    k = rec(client, LIVE | {"speed": 13, "speed_unit": "knot", "speed_source": "gps", "session_id": "k"})
    m = rec(client, LIVE | {"speed": 13, "speed_unit": "mps", "speed_source": "gps", "session_id": "m",
                            "vehicle_id": "other"})
    assert k["gps_speed_mps"] == pytest.approx(6.688, abs=1e-3) and m["gps_speed_mps"] == 13.0
    assert m["action"] == "COAST"
    assert k["action"] != "COAST"                     # 6.69 m/s di dalam pita → bukan COAST
    v = rec(client, LIVE | {"speed": 5.0, "speed_unit": "mps", "speed_source": "vesc"})
    assert v["status"] == "UNAVAILABLE" and "NON_GPS_SPEED_REJECTED" in v["reasons"]


# ------------------------------------------------------------------ syarat live
@pytest.mark.parametrize("patch,reason", [
    ({"gps_valid": False}, "GPS_INVALID"),
    ({"gps_valid": None}, "GPS_VALIDITY_UNKNOWN"),
    ({"gps_sats": 2}, "GPS_LOW_SATS"),
    ({"timestamp_ms": NOW_MS - 5000}, "STALE_DATA"),
    ({"timestamp_ms": NOW_MS + 5000}, "FUTURE_TIMESTAMP"),
    ({"timestamp_ms": None}, "TIMESTAMP_MISSING"),
    ({"drivetrain_id": "ratio_700"}, "VEHICLE_CONFIG_MISMATCH"),
])
def test_invalid_live_conditions_never_burn(client, patch, reason):
    r = rec(client, LIVE | {"gps_speed_mps": 3.0} | patch)          # 3.0 < v_low → akan BURN bila valid
    assert r["status"] == "UNAVAILABLE" and r["action"] is None and r["effective_action"] is None
    assert reason in r["reasons"] and r["messages"]


def test_replay_mode_skips_wall_clock(client):
    r = rec(client, {"gps_speed_mps": 3.0, "gps_valid": True, "mode": "replay", "timestamp_ms": 1000})
    assert r["status"] == "OK" and r["action"] == "BURN" and r["mode"] == "replay"


# ------------------------------------------------------------------ strategi tidak layak / basi
@pytest.mark.parametrize("best,top,reason", [
    ({"constraint_ok": False}, {}, "STRATEGY_INVALID"),
    (None, {"status": "INFEASIBLE", "active": False, "best": None}, "STRATEGY_NOT_OK"),
    (None, {"active": False, "status": "OK"}, "STRATEGY_INACTIVE"),
    (None, {"schema_version": None}, "STRATEGY_SCHEMA_MISMATCH"),
    (None, {"provenance": {"physics_sha256": "lama"}}, "STRATEGY_PHYSICS_MISMATCH"),
    (None, {"track": {"physics_track": "ppns", "drivetrain": "ratio_3300"}}, "STRATEGY_CONFIG_MISMATCH"),
    ({"v_low_mps": 8.0}, {}, "STRATEGY_INVALID"),
])
def test_unusable_strategy_unavailable(env, best, top, reason):
    env.write_strategy(best, **top)
    c = env.client()
    r = rec(c, LIVE | {"gps_speed_mps": 3.0})
    assert r["status"] == "UNAVAILABLE" and r["action"] is None and reason in r["reasons"]
    h = c.get("/health").get_json()
    assert h["status"] == "limited" and not h["strategy"]["usable"]


def test_strategy_replaced_while_running_no_stale_instruction(env):
    c = env.client()
    assert rec(c, LIVE | {"gps_speed_mps": 3.0})["action"] == "BURN"
    import os
    import time
    env.write_strategy(None, status="INFEASIBLE", active=False, best=None)
    f = env.tmp / "rep" / "strategy.json"
    os.utime(f, ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))     # pastikan mtime berubah
    r = rec(c, LIVE | {"gps_speed_mps": 3.0})
    assert r["status"] == "UNAVAILABLE" and r["action"] is None


def test_synthetic_strategy_rejected_live_allowed_demo(env):
    env.write_strategy(None, synthetic=True)
    c = env.client()
    assert "SYNTHETIC_STRATEGY_NOT_FOR_LIVE" in rec(c, LIVE | {"gps_speed_mps": 3.0})["reasons"]
    assert rec(c, LIVE | {"gps_speed_mps": 3.0, "mode": "demo"})["action"] == "BURN"


# ------------------------------------------------------------------ histeresis
def test_hold_requires_prior_action_in_same_session(client, env):
    r = rec(client, LIVE | {"gps_speed_mps": 6.5})
    assert r["status"] == "UNAVAILABLE" and r["reasons"] == ["HYSTERESIS_NOT_INITIALIZED"]
    assert rec(client, LIVE | {"gps_speed_mps": 5.0})["action"] == "BURN"
    env.clock[0] += 1
    r = rec(client, LIVE | {"gps_speed_mps": 6.5, "timestamp_ms": NOW_MS + 1000})
    assert r["action"] == "HOLD" and r["hold_action"] == "BURN" and r["effective_action"] == "BURN"
    env.clock[0] += 1
    assert rec(client, LIVE | {"gps_speed_mps": 7.5, "timestamp_ms": NOW_MS + 2000})["action"] == "COAST"
    env.clock[0] += 1
    r = rec(client, LIVE | {"gps_speed_mps": 6.5, "timestamp_ms": NOW_MS + 3000})
    assert r["hold_action"] == "COAST"


def test_state_cleared_after_invalid_sample_reconnect_and_gap(client, env):
    assert rec(client, LIVE | {"gps_speed_mps": 5.0})["action"] == "BURN"
    rec(client, LIVE | {"gps_speed_mps": 6.5, "gps_valid": False})                # sampel invalid → state hapus
    assert rec(client, LIVE | {"gps_speed_mps": 6.5})["reasons"] == ["HYSTERESIS_NOT_INITIALIZED"]

    assert rec(client, LIVE | {"gps_speed_mps": 5.0})["action"] == "BURN"
    r = rec(client, LIVE | {"gps_speed_mps": 6.5, "session_id": "s2"})             # reconnect = sesi baru
    assert r["reasons"] == ["HYSTERESIS_NOT_INITIALIZED"]

    assert rec(client, LIVE | {"gps_speed_mps": 5.0, "session_id": "s3"})["action"] == "BURN"
    env.clock[0] += 10
    r = rec(client, LIVE | {"gps_speed_mps": 6.5, "session_id": "s3", "timestamp_ms": NOW_MS + 10_000})
    assert r["reasons"] == ["HYSTERESIS_NOT_INITIALIZED"]                         # jeda 10 s > 3 s


def test_two_vehicles_do_not_share_state(client):
    assert rec(client, LIVE | {"gps_speed_mps": 5.0, "vehicle_id": "A"})["action"] == "BURN"
    assert rec(client, LIVE | {"gps_speed_mps": 6.5, "vehicle_id": "B"})["status"] == "UNAVAILABLE"
    assert rec(client, LIVE | {"gps_speed_mps": 6.5, "vehicle_id": "A"})["hold_action"] == "BURN"


def test_client_held_state_contract(client):
    r = rec(client, LIVE | {"gps_speed_mps": 6.5, "session_id": None, "previous_action": "COAST"})
    assert r["action"] == "HOLD" and r["hold_action"] == "COAST"
    assert client.post("/predict", json=LIVE | {"gps_speed_mps": 6.5, "previous_action": "HOLD"}).status_code == 400


# ------------------------------------------------------------------ batch
@pytest.mark.parametrize("raw", ["[1,2]", '"samples"', "null", '{"samples": []}', '{"samples": "x"}', "{}"])
def test_batch_bad_body_400(client, raw):
    r = client.post("/predict/batch", data=raw, content_type="application/json")
    assert r.status_code == 400 and r.get_json()["success"] is False


def test_batch_max_and_mixed(client, env):
    big = {"samples": [{"gps_speed_mps": 1.0}] * (env.cfg["inference"]["max_batch"] + 1)}
    assert client.post("/predict/batch", json=big).status_code == 400
    samples = [LIVE | {"gps_speed_mps": 5.0}, "teks", None, [], LIVE | {"gps_speed_mps": -1},
               LIVE | {"gps_speed_mps": 6.5}, LIVE | {"gps_speed_mps": 6.5, "gps_valid": False}]
    r = client.post("/predict/batch", json={"samples": samples})
    assert r.status_code == 200
    res = r.get_json()["results"]
    assert [x["success"] for x in res] == [True, False, False, False, False, True, True]
    recs = [x["prediction"]["recommendation"] for x in res if x["success"]]
    assert [x["action"] for x in recs] == ["BURN", "HOLD", None]              # fungsi keputusan yang sama, berurutan


# ------------------------------------------------------------------ health / mode terbatas
def test_health_and_model_info(client):
    h = client.get("/health").get_json()
    assert h["status"] == "ok" and h["contract_version"] == "2" and h["advisory_only"] is True
    assert h["strategy"]["usable"] and h["strategy"]["track"]["drivetrain"] == "ratio_3300"
    assert h["current_model"]["loaded"] and "VALIDATION" in h["current_model"]["anomaly_threshold_source"]
    mi = client.get("/model-info").get_json()
    assert mi["features"] == FEATS and mi["strategy_best"]["v_low_mps"] == 5.8


def test_missing_model_limited_mode_still_recommends(tmp_path, cfg, track_cfg):
    e = Env(tmp_path, cfg, track_cfg)
    e.write_strategy()
    c = e.client()
    h = c.get("/health").get_json()
    assert h["status"] == "limited" and "MODEL_NOT_FOUND" in h["limited_reasons"][0]
    assert "main.py train" in h["current_model"]["reason"]
    p = c.post("/predict", json=LIVE | {"gps_speed_mps": 5.0, "duty_cycle": 0.5, "input_voltage": 58.0,
                                        "erpm": 3000}).get_json()["prediction"]
    assert p["recommendation"]["action"] == "BURN"
    assert p["current"]["status"] == "UNAVAILABLE" and p["current_in_amps"] is None


def test_nothing_available_still_no_500(tmp_path, cfg, track_cfg):
    e = Env(tmp_path, cfg, track_cfg)
    e.phys.unlink()
    c = e.client()
    assert c.get("/health").get_json()["status"] == "limited"
    r = rec(c, LIVE | {"gps_speed_mps": 3.0})
    assert r["status"] == "UNAVAILABLE" and "STRATEGY_MISSING" in r["reasons"]
