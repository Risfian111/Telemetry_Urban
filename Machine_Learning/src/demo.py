"""Demo end-to-end TANPA data kendaraan: 6 run SINTETIS deterministik → ingest → train → optimize → uji endpoint.

Semua keluaran di folder terpisah (default Machine_Learning/demo_output/, diabaikan git) dan berlabel SYNTHETIC.
Strategi demo ditandai `synthetic: true` → server MENOLAKNYA di mode live (SYNTHETIC_STRATEGY_NOT_FOR_LIVE).
Jangan menyalin artefak demo ke models/artifacts/ atau reports/.
"""
from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any

from src.config import ROOT, apply_output_root, load_settings, load_yaml
from src.io_utils import atomic_write_json
from src.synthetic import SYNTHETIC_LABEL, write_synthetic_raw

MARKER = ".synthetic_demo"


def demo_config(out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = load_settings()
    cfg["synthetic"] = True
    apply_output_root(cfg, out)
    cfg["paths"]["raw_dir"] = str(out / "data" / "raw")
    cfg["models"]["mlp"]["epochs"] = 8                  # demo cepat; bukan setelan produksi
    cfg["physics"]["n_bootstrap"] = 10
    track = copy.deepcopy(load_yaml("track.yaml"))
    track["track"]["drivetrain"] = "ratio_700"          # data sintetis: erpm = 700·v
    track["ga"] |= {"population": 24, "generations": 15}
    track["grid"] = {"n_speed": 10, "n_power": 5}
    return cfg, track


def run_demo(out: Path | None = None, n_runs: int = 6) -> int:
    from src.inference.predictor import Predictor
    from src.inference.server import create_app
    from src.optimization.strategy import run_optimize
    from src.training.pipeline import run_ingest, train_all

    out = (out or ROOT / "demo_output").resolve()
    if out.exists():
        if not (out / MARKER).exists():
            raise SystemExit(f"{out} sudah ada dan bukan folder demo — pilih --output-root lain")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MARKER).write_text(f"{SYNTHETIC_LABEL} demo output — bukan data kendaraan\n", encoding="utf-8")
    cfg, track = demo_config(out)
    t0 = time.time()
    write_synthetic_raw(Path(cfg["paths"]["raw_dir"]), n_runs=n_runs)
    _, report, split = run_ingest(cfg)
    train = train_all(cfg)
    strat = run_optimize(cfg, track_cfg=track)

    client = create_app(cfg, Predictor(cfg, track_cfg=track)).test_client()
    now_ms = time.time() * 1000
    checks = {}
    h = client.get("/health").get_json()
    checks["health"] = {"status": h["status"], "strategy_usable": h["strategy"]["usable"],
                        "strategy_synthetic": h["strategy"]["synthetic"]}
    base = {"gps_valid": True, "gps_sats": 9, "session_id": "demo-1", "timestamp_ms": now_ms}
    live = client.post("/predict", json=base | {"gps_speed_mps": 4.0, "mode": "live"}).get_json()
    checks["live_rejects_synthetic"] = live["prediction"]["recommendation"]["reasons"]
    seq = []
    for i, v in enumerate([4.0, 6.0, 9.0, 6.0, 4.0]):
        r = client.post("/predict", json=base | {"gps_speed_mps": v, "mode": "demo",
                                                 "timestamp_ms": now_ms + i * 1000}).get_json()
        rec = r["prediction"]["recommendation"]
        seq.append({"gps_speed_mps": v, "status": rec["status"], "action": rec["action"],
                    "effective_action": rec["effective_action"], "reasons": rec["reasons"]})
    checks["demo_sequence"] = seq
    bad = client.post("/predict", json={"gps_speed_mps": -1, "gps_valid": True}).status_code
    batch = client.post("/predict/batch", json={"samples": [base | {"gps_speed_mps": 4.0, "mode": "demo"},
                                                            "bukan-objek", None]}).get_json()
    checks["invalid_payload_http"] = bad
    checks["batch_success"] = [x["success"] for x in batch["results"]]

    summary = {
        "label": SYNTHETIC_LABEL, "warning": "Data SINTETIS — bukan pengukuran kendaraan. Jangan diaktifkan live.",
        "output_root": str(out), "runtime_s": round(time.time() - t0, 1),
        "ingest": {"files": int(len(report)), "ok": int((report.status == "ok").sum()),
                   "split": {s: list(split.values()).count(s) for s in ("train", "val", "test")}},
        "physics": {k: train["physics"][k] for k in ("c0", "c2", "alpha", "beta")},
        "chosen_models": {t: train[t]["chosen"] for t in cfg["tasks"]},
        "strategy": strat["summary"], "endpoint_checks": checks,
    }
    atomic_write_json(out / "DEMO_SUMMARY.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    ok = (strat["status"] == "OK" and checks["health"]["strategy_usable"]
          and "SYNTHETIC_STRATEGY_NOT_FOR_LIVE" in checks["live_rejects_synthetic"]
          and bad == 400 and checks["batch_success"] == [True, False, False]
          and all(s["action"] != "BURN" or s["gps_speed_mps"] <= 6.0 for s in seq))
    print(f"\nDEMO {'OK' if ok else 'GAGAL'} — keluaran SINTETIS di {out}")
    return 0 if ok else 1
