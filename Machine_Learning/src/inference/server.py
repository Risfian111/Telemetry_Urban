"""Server inference (kontrak v2 — docs/INTEGRATION.md). Hanya SARAN untuk driver; tidak mengendalikan VESC.

Endpoint:
    GET  /health         status + mode terbatas (alasan) + strategi aktif
    GET  /model-info     fitur, rentang latih, metrik test, ambang anomali (dari validation), strategi
    POST /predict        satu sampel → 200 (rekomendasi OK/UNAVAILABLE) atau 400 (payload melanggar skema)
    POST /predict/batch  {"samples": [...]} → keputusan diproses BERURUTAN dengan fungsi yang sama
"""
from __future__ import annotations

import logging
from typing import Any

from flask import Flask, jsonify, request
from flask_cors import CORS

from src.inference.predictor import CONTRACT_VERSION, Predictor, SchemaError

log = logging.getLogger(__name__)


def create_app(cfg: dict[str, Any], predictor: Predictor | None = None) -> Flask:
    app = Flask(__name__)
    CORS(app)
    pred = predictor or Predictor(cfg)
    max_batch = int(cfg["inference"].get("max_batch", 5000))

    def bad(msg: str, code: int = 400):
        return jsonify({"success": False, "contract_version": CONTRACT_VERSION, "error": msg}), code

    @app.errorhandler(Exception)
    def _unexpected(e):  # bug internal — tetap JSON, tidak membocorkan traceback
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return bad(e.description or e.name, e.code or 500)
        log.exception("error tak terduga")
        return bad("internal error", 500)

    @app.get("/health")
    def health():
        return jsonify(pred.health())

    @app.get("/model-info")
    def model_info():
        return jsonify(pred.info())

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return bad("body harus JSON object")
        try:
            return jsonify({"success": True, "contract_version": CONTRACT_VERSION, "prediction": pred.predict(body)})
        except SchemaError as e:
            return bad(str(e))

    @app.post("/predict/batch")
    def predict_batch():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return bad("body harus JSON object {'samples': [...]}")
        samples = body.get("samples")
        if not isinstance(samples, list) or not samples:
            return bad("butuh {'samples': [...]} berisi minimal 1 sampel")
        if len(samples) > max_batch:
            return bad(f"maks {max_batch} sampel")
        out = []
        for s in samples:
            try:
                out.append({"success": True, "prediction": pred.predict(s)})
            except SchemaError as e:
                out.append({"success": False, "error": str(e)})
        return jsonify({"success": True, "contract_version": CONTRACT_VERSION, "results": out})

    return app
