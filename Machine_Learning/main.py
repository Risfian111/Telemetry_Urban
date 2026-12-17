"""CLI tunggal pipeline ML Nogogeni Electric.

    python main.py ingest      # raw VESC → data/processed + reports/ingest_report.csv
    python main.py train       # fit fisika + train & evaluasi model → models/artifacts
    python main.py optimize    # GA strategi pulse-and-glide → reports/strategy.json
    python main.py serve       # server inference (port 8001, dipanggil server.js)
    python main.py all         # ingest + train + optimize
"""
from __future__ import annotations

import argparse
import json
import logging
import sys


def _setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass


def cmd_ingest(cfg):
    from src.training.pipeline import run_ingest
    data, report, split = run_ingest(cfg)
    ok = report[report.status == "ok"]
    print(f"\nFile: {len(report)} | ok: {len(ok)} | duplikat: {(report.status == 'duplicate').sum()} "
          f"| ditolak: {(report.status == 'rejected').sum()}")
    for _, r in report[report.status != "ok"].iterrows():
        print(f"  [{r.status}] {r.file}: {r.reasons}")
    print(f"Baris bersih: {len(data):,} | run per split: "
          f"{ {s: list(split.values()).count(s) for s in ('train', 'val', 'test')} }")
    print("\nWh/km per run (terukur, dari VESC + jarak GPS):")
    cols = ["run_id", "track_id", "drivetrain_id", "split", "wh_vesc", "distance_m", "wh_per_km",
            "avg_moving_speed_mps", "coast_fraction"]
    print(ok.sort_values("wh_per_km")[cols].round(2).to_string(index=False))


def cmd_train(cfg):
    from src.training.pipeline import train_all
    res = train_all(cfg)
    p = res["physics"]
    print("\n== Model fisika (fit di run train) ==")
    print(f"  c0={p['c0']:.4f} m/s² (Crr≈{p['c0'] / 9.81:.4f})  c2={p['c2']:.6f} 1/m  "
          f"α=M/η={p['alpha']:.1f} kg  β={p['beta']:.1f} W")
    for t, v in p["track_coast"].items():
        print(f"  coast {t}: c0={v['c0']:.4f} c2={v['c2']:.6f} (n={v['n_points']})")
    for t, v in p["drivetrain_burn"].items():
        print(f"  burn {t}: α={v['alpha']:.1f} kg β={v['beta']:.1f} W (n_seg={v['n_segments']}, "
              f"P_burn p5–p95={v['burn_power_range_w'][0]:.0f}–{v['burn_power_range_w'][1]:.0f} W)")
    for task in cfg["tasks"]:
        r = res[task]
        print(f"\n== {task} — terpilih: {r['chosen']} ==")
        for name, m in r["metrics"].items():
            parts = [f"{t}: MAE {x['mae']:.3f} R² {x['r2']:.3f}" for t, x in m["test"].items()]
            print(f"  {name:8s} val_score={m['val_score']:.4f} | TEST " + " | ".join(parts))
        if "energy_test_runs" in r:
            print("\n  Energi run TEST (Wh) — prediksi dari jejak kecepatan GPS saja:")
            print(r["energy_test_runs"].round(2).to_string(index=False))


def cmd_optimize(cfg):
    from src.optimization.strategy import run_optimize
    res = run_optimize(cfg)
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))


def cmd_serve(cfg, host=None, port=None):
    from src.inference.server import create_app
    inf = cfg["inference"]
    create_app(cfg).run(host=host or inf["host"], port=port or inf["port"], threaded=True)


def main(argv=None):
    _setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["ingest", "train", "optimize", "serve", "all"])
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    a = ap.parse_args(argv)
    from src.config import load_settings
    cfg = load_settings()
    if a.command in ("ingest", "all"):
        cmd_ingest(cfg)
    if a.command in ("train", "all"):
        cmd_train(cfg)
    if a.command in ("optimize", "all"):
        cmd_optimize(cfg)
    if a.command == "serve":
        cmd_serve(cfg, a.host, a.port)


if __name__ == "__main__":
    main()
