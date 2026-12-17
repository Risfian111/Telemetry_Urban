"""Server inference tunggal (menggantikan ai_server.py & inference.py lama).

Endpoint:
    GET  /health       status + versi model
    GET  /model-info   fitur, rentang latih, metrik test, strategi aktif
    POST /predict      satu sampel (format yang dikirim server.js)
    POST /predict/batch  {"samples": [...]}
"""
from __future__ import annotations

import logging
from typing import Any

from flask import Flask, jsonify, request
from flask_cors import CORS

from src.inference.predictor import Predictor

log = logging.getLogger(__name__)
MAX_BATCH = 5000


def create_app(cfg: dict[str, Any], predictor: Predictor | None = None) -> Flask:
    app = Flask(__name__)
    CORS(app)
    pred = predictor or Predictor(cfg)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": pred.meta["chosen_model"],
                        "created_utc": pred.meta["created_utc"], "requests": pred.n_requests,
                        "strategy_loaded": pred.strategy is not None})

    @app.get("/model-info")
    def model_info():
        return jsonify(pred.info())

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"success": False, "error": "body harus JSON object"}), 400
        try:
            return jsonify({"success": True, "prediction": pred.predict(body)})
        except ValueError as e:
            return jsonify({"success": False, "error": str(e)}), 400

    @app.post("/predict/batch")
    def predict_batch():
        body = request.get_json(silent=True) or {}
        samples = body.get("samples")
        if not isinstance(samples, list) or not samples:
            return jsonify({"success": False, "error": "butuh {'samples': [...]}"}), 400
        if len(samples) > MAX_BATCH:
            return jsonify({"success": False, "error": f"maks {MAX_BATCH} sampel"}), 400
        out = []
        for s in samples:
            try:
                out.append({"success": True, "prediction": pred.predict(s)})
            except (ValueError, AttributeError) as e:
                out.append({"success": False, "error": str(e)})
        return jsonify({"success": True, "results": out})

    return app
