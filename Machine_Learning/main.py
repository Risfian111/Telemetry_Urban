"""CLI tunggal pipeline ML Nogogeni Electric (hanya SARAN untuk driver; tidak mengendalikan VESC).

    python main.py ingest      # raw VESC → data/processed + reports/ingest_report.csv
    python main.py train       # fit fisika + train & evaluasi model → models/artifacts
    python main.py optimize    # GA strategi pulse-and-glide → reports/strategy.json (atomik)
    python main.py serve       # server inference (port 8001, dipanggil server.js)
    python main.py all         # ingest + train + optimize
    python main.py demo        # data SINTETIS → pipeline penuh + uji endpoint, di demo_output/

Opsi:
    --output-root DIR   tulis processed/, models/artifacts/, reports/ ke DIR (artefak asli tidak tersentuh)
    --raw-dir DIR       baca log VESC dari DIR (default data/raw)

Exit code: 0 = OK, 2 = strategi tidak layak / konfigurasi tidak valid.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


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
    print(f"\nFile: {len(report)} | lolos fitting: {len(ok)} | layak dibandingkan: {int(ok.comparable.sum())} "
          f"| duplikat: {(report.status == 'duplicate').sum()} | ditolak: {(report.status == 'rejected').sum()}")
    for _, r in report[report.status != "ok"].iterrows():
        print(f"  [{r.status}] {r.file}: {r.reasons}")
    for _, r in ok[~ok.comparable.astype(bool)].iterrows():
        print(f"  [tidak layak dibandingkan] {r.run_id}: {r.comparable_reasons}")
    print(f"Baris bersih: {len(data):,} | run per split: "
          f"{ {s: list(split.values()).count(s) for s in ('train', 'val', 'test')} }")
    print("\nWh/km per run (TERUKUR: ∫V·I dt neto / ∫v_GPS dt pada interval valid yang sama):")
    cols = ["run_id", "track_id", "drivetrain_id", "split", "comparable", "coverage", "distance_m",
            "wh_comparable", "wh_per_km", "km_per_kwh", "avg_moving_speed_mps"]
    print(ok.sort_values("wh_per_km")[cols].round(3).to_string(index=False))


def cmd_train(cfg):
    from src.training.pipeline import train_all
    res = train_all(cfg)
    p = res["physics"]
    u = (p.get("uncertainty") or {}).get("params", {})

    def ci(k):
        return f" [p5–p95 {u[k]['p5']:.4g}–{u[k]['p95']:.4g}]" if k in u else ""
    print("\n== Model fisika (fit di run train) ==")
    print(f"  c0={p['c0']:.4f} m/s²{ci('c0')}  c2={p['c2']:.6f} 1/m{ci('c2')}")
    print(f"  α=M/η={p['alpha']:.1f} kg{ci('alpha')}  β={p['beta']:.1f} W{ci('beta')}  (hambatan burn: {p['burn_resistance']})")
    for t, v in p["track_coast"].items():
        print(f"  coast {t}: c0={v['c0']:.4f}{ci(f'coast_{t}_c0')} c2={v['c2']:.6f}{ci(f'coast_{t}_c2')} "
              f"(n={v['n_points']}, run={len(v.get('runs', []))})")
    for t, v in p["drivetrain_burn"].items():
        print(f"  burn {t}: α={v['alpha']:.1f}{ci(f'burn_{t}_alpha')} kg β={v['beta']:.1f}{ci(f'burn_{t}_beta')} W "
              f"(n_seg={v['n_segments']}, run={len(v['runs'])}, "
              f"P_burn p5–p95={v['burn_power_range_w'][0]:.0f}–{v['burn_power_range_w'][1]:.0f} W)")
    for f in p.get("fit_report", {}).get("fallbacks", []):
        print(f"  FALLBACK: {f}")
    for mode, c in res["physics_comparison"].items():
        e = c.get("val_energy", {})
        print(f"  hambatan burn={mode}: α={c.get('alpha', float('nan')):.1f} β={c.get('beta', float('nan')):.1f} | "
              f"VAL MAE Wh/km per run {e.get('mae_wh_per_km', float('nan')):.3f}")
    for task in cfg["tasks"]:
        r = res[task]
        print(f"\n== {task} — terpilih: {r['chosen']} (dari VALIDATION) ==")
        for name, m in r["metrics"].items():
            parts = [f"{t}: MAE {x['mae']:.3f} R² {x['r2'] if x['r2'] is None else round(x['r2'], 3)}"
                     for t, x in m["test"].items()]
            ve = m.get("val_energy", {})
            extra = f" | VAL MAE Wh/km {ve['mae_wh_per_km']:.3f}" if "mae_wh_per_km" in ve else ""
            print(f"  {name:12s} val_score={m['val_score']:.4f}{extra} | TEST " + " | ".join(parts))
        if r.get("anomaly"):
            print(f"  ambang anomali (VALIDATION q99.5): {r['anomaly']['threshold']}")
        if "energy_test_runs" in r:
            et = r["energy_test_runs"]
            cols = ["run_id", "wh_per_km_measured"] + [c for c in et if c.startswith("err_wh_per_km_")]
            print("\n  Run TEST — galat Wh/km (prediksi dari jejak kecepatan TERUKUR, hanya dilaporkan):")
            print(et[cols].round(3).to_string(index=False))
    print("\nCatatan: strategi lama TIDAK cocok dengan physics.json baru → jalankan `python main.py optimize`.")


def cmd_optimize(cfg, track_cfg=None) -> int:
    from src.optimization.strategy import run_optimize
    res = run_optimize(cfg, track_cfg=track_cfg)
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False, default=str))
    return 0 if res["status"] == "OK" else 2


def cmd_serve(cfg, host=None, port=None):
    from src.inference.server import create_app
    inf = cfg["inference"]
    create_app(cfg).run(host=host or inf["host"], port=port or inf["port"], threaded=True)


def main(argv=None) -> int:
    _setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["ingest", "train", "optimize", "serve", "all", "demo"])
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--output-root", help="folder keluaran terpisah (processed/artifacts/reports)")
    ap.add_argument("--raw-dir", help="folder log VESC mentah")
    a = ap.parse_args(argv)
    from src.config import apply_output_root, load_settings
    if a.command == "demo":
        from src.demo import run_demo
        return run_demo(Path(a.output_root) if a.output_root else None)
    cfg = load_settings()
    if a.output_root:
        apply_output_root(cfg, Path(a.output_root))
    if a.raw_dir:
        cfg["paths"]["raw_dir"] = str(Path(a.raw_dir).resolve())
    rc = 0
    if a.command in ("ingest", "all"):
        cmd_ingest(cfg)
    if a.command in ("train", "all"):
        cmd_train(cfg)
    if a.command in ("optimize", "all"):
        rc = cmd_optimize(cfg)
    if a.command == "serve":
        cmd_serve(cfg, a.host, a.port)
    return rc


if __name__ == "__main__":
    sys.exit(main())
