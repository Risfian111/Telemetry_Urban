"""Pipeline reproducible: ingest → split per run → train kandidat → pilih via VALIDASI → evaluasi di TEST.

Artefak (models/artifacts/):
    <task>/model.joblib      model terpilih (scaler di dalamnya)
    <task>/metadata.json     fitur, target, rentang fitur (OOD), run split, hash dataset, metrik
    physics.json             parameter model fisika (dipakai strategi & server)
Laporan (reports/): ingest_report.csv, metrics_<task>.json, energy_test_runs.csv, figures/*.png
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from src.config import load_yaml, path
from src.data.ingest import build_dataset
from src.data.split import split_runs
from src.models.physics import PhysicsPowerModel
from src.models.registry import make_model

log = logging.getLogger(__name__)

PROCESSED_FILE = "telemetry_clean.csv"
SPLIT_FILE = "split.json"


# ---------------------------------------------------------------- ingest
def run_ingest(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    tracks = load_yaml("track.yaml").get("known_tracks", {})
    data, report = build_dataset(cfg, path(cfg, "raw_dir"), tracks)
    run_tracks = data.groupby("run_id")["track_id"].first().to_dict()
    sp = cfg["split"]
    split = split_runs(run_tracks, sp["seed"], sp["val_fraction"], sp["test_fraction"])
    report["split"] = report["run_id"].map(split).fillna("")

    out = path(cfg, "processed_dir")
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / PROCESSED_FILE, index=False)
    (out / SPLIT_FILE).write_text(json.dumps(split, indent=2), encoding="utf-8")
    rep_dir = path(cfg, "reports_dir")
    rep_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(rep_dir / "ingest_report.csv", index=False)
    return data, report, split


def load_processed(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, str], str]:
    out = path(cfg, "processed_dir")
    f = out / PROCESSED_FILE
    if not f.exists():
        raise FileNotFoundError(f"{f} belum ada — jalankan `python main.py ingest` dulu")
    data = pd.read_csv(f, low_memory=False)
    split = json.loads((out / SPLIT_FILE).read_text(encoding="utf-8"))
    return data, split, hashlib.md5(f.read_bytes()).hexdigest()


# ---------------------------------------------------------------- metrics
def regression_metrics(y: np.ndarray, p: np.ndarray, names: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for j, n in enumerate(names):
        e = p[:, j] - y[:, j]
        ss_tot = float(np.sum((y[:, j] - y[:, j].mean()) ** 2))
        out[n] = {
            "mae": float(np.mean(np.abs(e))),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "r2": float(1 - np.sum(e ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        }
    return out


def selection_score(y: np.ndarray, p: np.ndarray, y_train_std: np.ndarray) -> float:
    """Rata-rata MAE ternormalisasi (agar target beda satuan setara)."""
    return float(np.mean(np.mean(np.abs(p - y), axis=0) / np.maximum(y_train_std, 1e-9)))


def run_energy_table(df: pd.DataFrame, pred_power: dict[str, np.ndarray]) -> pd.DataFrame:
    """Energi per run (Wh): terukur vs prediksi tiap model."""
    rows = []
    for rid, idx in df.groupby("run_id").indices.items():
        g = df.iloc[idx]
        dt = g["dt_s"].to_numpy()
        dist_km = float((g["speed_mps"] * g["dt_s"]).sum()) / 1000
        r = {"run_id": rid, "track_id": g["track_id"].iloc[0], "distance_km": dist_km,
             "wh_measured": float((g["power_in_w"].to_numpy() * dt).sum() / 3600)}
        for name, p in pred_power.items():
            r[f"wh_{name}"] = float((p[idx] * dt).sum() / 3600)
            r[f"err_pct_{name}"] = 100 * (r[f"wh_{name}"] - r["wh_measured"]) / r["wh_measured"]
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- training
def _rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["phase"] != "stop"].reset_index(drop=True)


def train_physics(df_train: pd.DataFrame, cfg: dict[str, Any]) -> PhysicsPowerModel:
    ph = cfg["physics"]
    return PhysicsPowerModel().fit(df_train, ph["min_fit_speed_mps"], ph["min_coast_segment_s"])


def train_task(task: str, data: pd.DataFrame, split: dict[str, str], cfg: dict[str, Any],
               dataset_hash: str, physics: PhysicsPowerModel | None = None) -> dict[str, Any]:
    tc = cfg["tasks"][task]
    feats, targs = tc["features"], tc["targets"]
    seed = cfg["split"]["seed"]
    d = _rows(data)
    part = d["run_id"].map(split)
    tr, va, te = d[part == "train"], d[part == "val"], d[part == "test"]
    Xtr, ytr = tr[feats].to_numpy(float), tr[targs].to_numpy(float)
    Xva, yva = va[feats].to_numpy(float), va[targs].to_numpy(float)
    Xte, yte = te[feats].to_numpy(float), te[targs].to_numpy(float)
    ystd = ytr.std(axis=0)

    cands: dict[str, Any] = {}
    for name in cfg["models"]["candidates"]:
        log.info("[%s] train %s (%d baris)", task, name, len(Xtr))
        cands[name] = make_model(name, cfg["models"], seed).fit(Xtr, ytr, Xva, yva)
    if task == "battery_power" and physics is not None and feats == ["speed_mps", "accel_mps2"]:
        cands["physics"] = physics

    results = {}
    for name, m in cands.items():
        pv, pt = m.predict(Xva), m.predict(Xte)
        results[name] = {
            "val_score": selection_score(yva, pv, ystd),
            "val": regression_metrics(yva, pv, targs),
            "test": regression_metrics(yte, pt, targs),
        }
    chosen = min(results, key=lambda n: results[n]["val_score"])   # pilih dari VALIDASI saja
    log.info("[%s] terpilih: %s", task, chosen)

    art = path(cfg, "artifacts_dir") / task
    art.mkdir(parents=True, exist_ok=True)
    joblib.dump(cands[chosen], art / "model.joblib")
    ranges = {f: {"min": float(tr[f].min()), "max": float(tr[f].max()),
                  "p01": float(tr[f].quantile(0.01)), "p99": float(tr[f].quantile(0.99))} for f in feats}
    meta = {
        "task": task, "description": tc.get("description", ""),
        "features": feats, "targets": targs, "chosen_model": chosen,
        "feature_ranges_train": ranges,
        "runs": {s: sorted(r for r, v in split.items() if v == s) for s in ("train", "val", "test")},
        "n_rows": {"train": len(tr), "val": len(va), "test": len(te)},
        "dataset_md5": dataset_hash, "seed": seed,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "metrics": results,
    }
    (art / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rep = path(cfg, "reports_dir")
    (rep / f"metrics_{task}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _plot_pred_vs_actual(yte, cands[chosen].predict(Xte), targs, f"{task} — {chosen} (run test)",
                         rep / "figures" / f"pred_vs_actual_{task}.png")

    out = {"chosen": chosen, "metrics": results}
    if task == "battery_power":
        preds = {n: np.clip(m.predict(Xte)[:, 0], 0, None) for n, m in cands.items()}
        if physics is not None:   # fisika + parameter lintasan & drivetrain milik run (info kontekstual)
            preds["physics_ctx"] = physics.predict_power_context(te.reset_index(drop=True))
        et = run_energy_table(te, preds)
        et.to_csv(rep / "energy_test_runs.csv", index=False)
        out["energy_test_runs"] = et
        _plot_energy(et, list(preds), rep / "figures" / "energy_test_runs.png")
    return out


def train_all(cfg: dict[str, Any]) -> dict[str, Any]:
    data, split, h = load_processed(cfg)
    train_df = data[data["run_id"].map(split) == "train"]
    physics = train_physics(train_df, cfg)
    art = path(cfg, "artifacts_dir")
    art.mkdir(parents=True, exist_ok=True)
    phys = physics.to_dict() | {"dataset_md5": h,
                                "train_runs": sorted(r for r, v in split.items() if v == "train")}
    (art / "physics.json").write_text(json.dumps(phys, indent=2), encoding="utf-8")
    log.info("physics: %s", {k: phys[k] for k in ("c0", "c2", "alpha", "beta")})
    results = {"physics": phys}
    for task in cfg["tasks"]:
        results[task] = train_task(task, data, split, cfg, h, physics)
    return results


# ---------------------------------------------------------------- plots
def _plot_pred_vs_actual(y, p, names, title, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5), squeeze=False)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), size=min(20000, len(y)), replace=False)
    for j, (ax, n) in enumerate(zip(axes[0], names)):
        ax.scatter(y[idx, j], p[idx, j], s=2, alpha=0.25, color="#2a6fdb")
        lo, hi = float(min(y[:, j].min(), p[:, j].min())), float(max(y[:, j].max(), p[:, j].max()))
        ax.plot([lo, hi], [lo, hi], color="#444", lw=1)
        ax.set_xlabel(f"{n} terukur")
        ax.set_ylabel(f"{n} prediksi")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def _plot_energy(et: pd.DataFrame, models: list[str], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(et))
    w = 0.8 / (len(models) + 1)
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(et)), 4.5))
    ax.bar(x, et["wh_measured"], w, label="terukur (VESC)", color="#333")
    for k, m in enumerate(models, start=1):
        ax.bar(x + k * w, et[f"wh_{m}"], w, label=m)
    ax.set_xticks(x + w * len(models) / 2)
    ax.set_xticklabels(et["run_id"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Energi run (Wh)")
    ax.set_title("Energi per run TEST: terukur vs prediksi dari jejak kecepatan")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
