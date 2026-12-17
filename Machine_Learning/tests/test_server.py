"""Kontrak API yang dipakai server.js (POST http://127.0.0.1:8001/predict)."""
import json

import joblib
import numpy as np
import pytest

from src.inference.predictor import Predictor
from src.inference.server import create_app
from src.models.registry import LinearModel


@pytest.fixture
def app_client(tmp_path, cfg):
    cfg["paths"]["artifacts_dir"] = str(tmp_path / "art")
    cfg["paths"]["reports_dir"] = str(tmp_path / "rep")
    art = tmp_path / "art" / "motor_current"
    art.mkdir(parents=True)
    (tmp_path / "rep").mkdir()
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(0, 0.9, 3000), rng.uniform(55, 60, 3000), rng.uniform(0, 6000, 3000)]
    y = np.c_[15 * X[:, 0], 25 * X[:, 0]]
    joblib.dump(LinearModel().fit(X, y), art / "model.joblib")
    feats = ["duty_cycle", "input_voltage", "erpm"]
    ranges = {f: {"min": float(X[:, i].min()), "max": float(X[:, i].max()),
                  "p01": float(np.quantile(X[:, i], .01)), "p99": float(np.quantile(X[:, i], .99))}
              for i, f in enumerate(feats)}
    mt = {"current_in": {"mae": 0.5, "rmse": 0.6, "r2": 0.9}, "current_motor": {"mae": 1.0, "rmse": 1.2, "r2": 0.9}}
    meta = {"task": "motor_current", "features": feats, "targets": ["current_in", "current_motor"],
            "chosen_model": "linear", "feature_ranges_train": ranges, "dataset_md5": "x",
            "created_utc": "2026-12-17T00:00:00+00:00", "metrics": {"linear": {"test": mt}}}
    (art / "metadata.json").write_text(json.dumps(meta))
    (tmp_path / "rep" / "strategy.json").write_text(json.dumps({"best": {
        "v_low_mps": 5.8, "v_high_mps": 7.3, "burn_power_w": 600.0, "burn_current_a_at_nominal_v": 10.3}}))
    # tmp_path absolut → path() tetap benar karena ROOT / abs_path = abs_path
    app = create_app(cfg, Predictor(cfg))
    return app.test_client()


PAYLOAD = {"speed_meters_per_sec": 5.0, "duty_cycle": 0.5, "input_voltage": 58.0, "erpm": 3000,
           "temp_motor": 30, "temp_battery": 28}       # persis bentuk yang dikirim server.js


def test_predict_contract_for_server_js(app_client):
    r = app_client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.get_json()
    assert body["success"] is True
    p = body["prediction"]
    for k in ("current_in_amps", "current_motor_amps", "power_in_watts", "input_validity_score",
              "inference_time_ms", "recommendation"):
        assert k in p
    assert p["current_in_amps"] == pytest.approx(7.5, abs=0.3)
    assert p["power_in_watts"] == pytest.approx(p["current_in_amps"] * 58.0, rel=1e-3)
    assert p["recommendation"]["action"] == "BURN"          # 5.0 <= v_low 5.8


def test_recommendation_coast_and_hold(app_client):
    assert app_client.post("/predict", json=PAYLOAD | {"speed_meters_per_sec": 8.0}).get_json()[
        "prediction"]["recommendation"]["action"] == "COAST"
    assert app_client.post("/predict", json=PAYLOAD | {"speed_meters_per_sec": 6.5}).get_json()[
        "prediction"]["recommendation"]["action"] == "HOLD"


def test_ood_flagged(app_client):
    p = app_client.post("/predict", json=PAYLOAD | {"erpm": 26000}).get_json()["prediction"]
    assert p["degraded"] and "erpm" in p["out_of_range_features"]
    assert p["input_validity_score"] < 1


def test_residual_anomaly(app_client):
    p = app_client.post("/predict", json=PAYLOAD | {"current_in": 20.0}).get_json()["prediction"]
    assert p["residuals"]["current_in"]["anomaly"] is True


@pytest.mark.parametrize("bad", [{}, {"duty_cycle": "abc", "input_voltage": 58, "erpm": 1},
                                 {"duty_cycle": float("nan"), "input_voltage": 58, "erpm": 1}])
def test_bad_input_400(app_client, bad):
    r = app_client.post("/predict", json=bad) if bad else app_client.post("/predict", data="x")
    assert r.status_code == 400 and r.get_json()["success"] is False


def test_speed_only_gives_recommendation_without_current(app_client):
    # stream dashboard tidak punya duty_cycle → hanya rekomendasi, arus tidak dikarang
    p = app_client.post("/predict", json={"gps_speed_mps": 8.0, "current_in": 5.0}).get_json()["prediction"]
    assert p["recommendation"]["action"] == "COAST"
    assert p["current_in_amps"] is None and "residuals" not in p


def test_health_and_batch(app_client):
    assert app_client.get("/health").get_json()["status"] == "ok"
    r = app_client.post("/predict/batch", json={"samples": [PAYLOAD, {"x": 1}]}).get_json()
    assert [x["success"] for x in r["results"]] == [True, False]
