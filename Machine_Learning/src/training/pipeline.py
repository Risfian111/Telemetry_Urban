"""Pipeline reproducible: ingest → split per run → train kandidat → pilih via VALIDASI → evaluasi di TEST.

Aturan evaluasi:
- Pemilihan model & ambang anomali HANYA dari data validation. Test dihitung SETELAH pilihan dibekukan
  dan hanya dilaporkan (tidak pernah dipakai untuk tuning/kalibrasi alarm).
- battery_power dipilih dari galat Wh/km PER RUN di validation (bobot sama per run).
  motor_current dipilih dari MAE ternormalisasi per baris di validation.

Artefak (models/artifacts/):
    <task>/model.joblib      model terpilih (scaler di dalamnya)
    <task>/metadata.json     fitur, target, rentang fitur (OOD), run split, hash dataset, metrik, ambang anomali
    physics.json             parameter model fisika + ketidakpastian + provenance (dipakai strategi & server)
Laporan (reports/): ingest_report.csv, ingest_reason_counts.json, split_coverage.csv, metrics_<task>.json,
    energy_<split>_runs.csv, physics_fit.json, figures/*.png
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from src.config import load_yaml, path
from src.data.ingest import build_dataset, reason_counts
from src.data.split import coverage_table, split_runs
from src.io_utils import atomic_write_json, sha256_obj
from src.models.physics import PhysicsPowerModel
from src.models.registry import make_model

log = logging.getLogger(__name__)

PROCESSED_FILE = "telemetry_clean.csv"
SPLIT_FILE = "split.json"
MANIFEST_FILE = "manifest.json"
MIN_WH_FOR_PCT = 1.0          # galat % hanya untuk run dengan energi terukur ≥ 1 Wh (hindari denominator ~0)
UNITS = {"t_s": "s", "dt_s": "s", "speed_mps": "m/s", "accel_mps2": "m/s^2", "power_in_w": "W",
         "input_voltage": "V", "current_in": "A", "current_motor": "A", "duty_cycle": "fraksi -1..1",
         "erpm": "rpm listrik", "energy": "Wh", "distance": "m"}


def _versions() -> dict[str, str]:
    return {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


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
    atomic_write_json(out / SPLIT_FILE, split)
    manifest = {
        "synthetic": bool(cfg.get("synthetic", False)),
        "raw_dir": str(path(cfg, "raw_dir")),
        "files": report[["file", "md5", "status", "run_id"]].to_dict("records"),
        "dataset_md5": hashlib.md5((out / PROCESSED_FILE).read_bytes()).hexdigest(),
        "settings_sha256": sha256_obj({k: cfg[k] for k in ("ingest", "drivetrains", "split")}),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    atomic_write_json(out / MANIFEST_FILE, manifest)
    rep_dir = path(cfg, "reports_dir")
    rep_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(rep_dir / "ingest_report.csv", index=False)
    atomic_write_json(rep_dir / "ingest_reason_counts.json", reason_counts(report))
    coverage_table(report).to_csv(rep_dir / "split_coverage.csv", index=False)
    return data, report, split


def load_processed(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, str], str, dict[str, Any]]:
    out = path(cfg, "processed_dir")
    f = out / PROCESSED_FILE
    if not f.exists():
        raise FileNotFoundError(f"{f} belum ada — jalankan `python main.py ingest` dulu")
    data = pd.read_csv(f, low_memory=False)
    split = json.loads((out / SPLIT_FILE).read_text(encoding="utf-8"))
    mf = out / MANIFEST_FILE
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    return data, split, hashlib.md5(f.read_bytes()).hexdigest(), manifest


# ---------------------------------------------------------------- metrics
def regression_metrics(y: np.ndarray, p: np.ndarray, names: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for j, n in enumerate(names):
        e = p[:, j] - y[:, j]
        ss_tot = float(np.sum((y[:, j] - y[:, j].mean()) ** 2))
        out[n] = {
            "mae": float(np.mean(np.abs(e))),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "r2": float(1 - np.sum(e ** 2) / ss_tot) if ss_tot > 0 else None,
            "bias": float(np.mean(e)),
            "p95_abs_err": float(np.percentile(np.abs(e), 95)),
            "max_abs_err": float(np.max(np.abs(e))),
            "n": int(len(e)),
        }
    return out


def selection_score(y: np.ndarray, p: np.ndarray, y_train_std: np.ndarray) -> float:
    """Rata-rata MAE ternormalisasi (agar target beda satuan setara)."""
    return float(np.mean(np.mean(np.abs(p - y), axis=0) / np.maximum(y_train_std, 1e-9)))


def run_energy_table(df: pd.DataFrame, pred_power: dict[str, np.ndarray]) -> pd.DataFrame:
    """Energi & Wh/km per run (interval valid saja, dt_s = 0 di interval tidak valid): terukur vs prediksi."""
    rows = []
    for rid, idx in df.groupby("run_id").indices.items():
        g = df.iloc[idx]
        dt = g["dt_s"].to_numpy()
        dist_km = float((g["speed_mps"] * g["dt_s"]).sum()) / 1000
        wh = float((g["power_in_w"].to_numpy() * dt).sum() / 3600)
        r = {"run_id": rid, "track_id": g["track_id"].iloc[0], "drivetrain_id": g["drivetrain_id"].iloc[0],
             "distance_km": dist_km, "wh_measured": wh,
             "wh_per_km_measured": wh / dist_km if dist_km > 0.01 else np.nan}
        for name, p in pred_power.items():
            whp = float((p[idx] * dt).sum() / 3600)
            r[f"wh_{name}"] = whp
            r[f"err_wh_{name}"] = whp - wh
            r[f"err_pct_{name}"] = 100 * (whp - wh) / wh if abs(wh) >= MIN_WH_FOR_PCT else np.nan
            r[f"err_wh_per_km_{name}"] = (whp - wh) / dist_km if dist_km > 0.01 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def energy_summary(et: pd.DataFrame, name: str) -> dict[str, Any]:
    e = et[f"err_wh_per_km_{name}"].dropna().to_numpy()
    if len(e) == 0:
        return {"n_runs": 0}
    worst = et.loc[et[f"err_wh_per_km_{name}"].abs().idxmax()]
    pct = et[f"err_pct_{name}"].dropna()
    return {"n_runs": int(len(e)), "weighting": "rata-rata per run (bobot sama)",
            "mae_wh_per_km": float(np.mean(np.abs(e))), "rmse_wh_per_km": float(np.sqrt(np.mean(e ** 2))),
            "bias_wh_per_km": float(np.mean(e)),
            "mean_abs_pct": float(pct.abs().mean()) if len(pct) else None,
            "worst_run": str(worst["run_id"]), "worst_err_wh_per_km": float(worst[f"err_wh_per_km_{name}"])}


# ---------------------------------------------------------------- training
def _rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["phase"] != "stop"].reset_index(drop=True)


def train_physics(df_train: pd.DataFrame, cfg: dict[str, Any], mode: str | None = None,
                  n_boot: int | None = None) -> PhysicsPowerModel:
    ph = cfg["physics"]
    return PhysicsPowerModel().fit(df_train, ph["min_fit_speed_mps"], ph["min_coast_segment_s"],
                                   burn_resistance=mode or ph.get("burn_resistance", "track"),
                                   n_boot=ph.get("n_bootstrap", 0) if n_boot is None else n_boot,
                                   seed=cfg["split"]["seed"])


def _split_frames(data, split, feats, targs):
    d = _rows(data)
    part = d["run_id"].map(split)
    out = {}
    for s in ("train", "val", "test"):
        g = d[part == s].reset_index(drop=True)
        g = g.dropna(subset=feats + targs).reset_index(drop=True)
        if g.empty:
            raise ValueError(f"Split '{s}' kosong setelah filter — tambah run atau ubah split")
        out[s] = g
    return out


def train_task(task: str, data: pd.DataFrame, split: dict[str, str], cfg: dict[str, Any],
               dataset_hash: str, physics: PhysicsPowerModel | None = None,
               manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    tc = cfg["tasks"][task]
    feats, targs = tc["features"], tc["targets"]
    seed = cfg["split"]["seed"]
    fr = _split_frames(data, split, feats, targs)
    tr, va, te = fr["train"], fr["val"], fr["test"]
    Xtr, ytr = tr[feats].to_numpy(float), tr[targs].to_numpy(float)
    Xva, yva = va[feats].to_numpy(float), va[targs].to_numpy(float)
    Xte, yte = te[feats].to_numpy(float), te[targs].to_numpy(float)
    ystd = ytr.std(axis=0)

    cands: dict[str, Any] = {}
    for name in cfg["models"]["candidates"]:
        log.info("[%s] train %s (%d baris)", task, name, len(Xtr))
        cands[name] = make_model(name, cfg["models"], seed).fit(Xtr, ytr, Xva, yva)

    # prediktor daya per-baris untuk tabel energi (battery_power)
    power_fns: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {}
    if task == "battery_power":
        for n, m in cands.items():
            power_fns[n] = (lambda df, m=m: np.clip(m.predict(df[feats].to_numpy(float))[:, 0], 0, None))
        if physics is not None and feats == ["speed_mps", "accel_mps2"]:
            cands["physics"] = physics
            power_fns["physics"] = lambda df: physics.predict_power(df["speed_mps"], df["accel_mps2"])
            power_fns["physics_ctx"] = lambda df: physics.predict_power_context(df)

    def predict_rows(name: str, df: pd.DataFrame) -> np.ndarray:
        if name in cands:
            return cands[name].predict(df[feats].to_numpy(float))
        return np.asarray(power_fns[name](df), float)[:, None]

    names = list(dict.fromkeys(list(cands) + list(power_fns)))
    results: dict[str, Any] = {}
    for name in names:
        pv = predict_rows(name, va)
        results[name] = {"val_score": selection_score(yva, pv, ystd), "val": regression_metrics(yva, pv, targs)}
    sel_note = "MAE ternormalisasi per baris di VALIDATION"
    if task == "battery_power":
        et_val = run_energy_table(va, {n: f(va) for n, f in power_fns.items()})
        for n in power_fns:
            results.setdefault(n, {})["val_energy"] = energy_summary(et_val, n)
            results[n]["val_score"] = results[n]["val_energy"].get("mae_wh_per_km", np.inf)
        sel_note = "MAE Wh/km per run di VALIDATION (bobot sama per run)"
    chosen = min(results, key=lambda n: results[n]["val_score"])          # pilih dari VALIDASI saja
    log.info("[%s] terpilih: %s (%s)", task, chosen, sel_note)

    # ---- pilihan dibekukan; baru sekarang hitung TEST (hanya dilaporkan) ----
    for name in names:
        results[name]["test"] = regression_metrics(yte, predict_rows(name, te), targs)

    anomaly = None
    if task == "motor_current":
        r = np.abs(predict_rows(chosen, va) - yva)
        anomaly = {"method": "kuantil 99.5% |residual| model terpilih pada run VALIDATION",
                   "threshold": {t: float(np.quantile(r[:, j], 0.995)) for j, t in enumerate(targs)},
                   "n_val_rows": int(len(r)), "val_runs": sorted(va["run_id"].unique().tolist())}

    art = path(cfg, "artifacts_dir") / task
    art.mkdir(parents=True, exist_ok=True)
    model_obj = cands.get(chosen, physics)
    joblib.dump(model_obj, art / "model.joblib")
    ranges = {f: {"min": float(tr[f].min()), "max": float(tr[f].max()),
                  "p01": float(tr[f].quantile(0.01)), "p99": float(tr[f].quantile(0.99))} for f in feats}
    meta = {
        "task": task, "description": tc.get("description", ""),
        "features": feats, "targets": targs, "chosen_model": chosen, "selection": sel_note,
        "requires_context": chosen == "physics_ctx",
        "feature_ranges_train": ranges, "units": {k: UNITS.get(k, "") for k in feats + targs},
        "anomaly": anomaly,
        "runs": {s: sorted(r for r, v in split.items() if v == s) for s in ("train", "val", "test")},
        "n_rows": {"train": len(tr), "val": len(va), "test": len(te)},
        "dataset_md5": dataset_hash, "seed": seed, "synthetic": bool((manifest or {}).get("synthetic", False)),
        "settings_sha256": sha256_obj({k: cfg[k] for k in ("tasks", "models", "split", "physics")}),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": _versions(),
        "metrics": results,
        "test_note": "metrik test dihitung SETELAH pemilihan; tidak dipakai untuk tuning/alarm",
    }
    atomic_write_json(art / "metadata.json", meta)

    rep = path(cfg, "reports_dir")
    atomic_write_json(rep / f"metrics_{task}.json", {"chosen": chosen, "selection": sel_note, "models": results,
                                                     "anomaly": anomaly})
    _plot_pred_vs_actual(yte, predict_rows(chosen, te), targs,
                         f"{task} — {chosen} (run test)", rep / "figures" / f"pred_vs_actual_{task}.png")

    out = {"chosen": chosen, "metrics": results, "anomaly": anomaly}
    if task == "battery_power":
        et_val.to_csv(rep / "energy_val_runs.csv", index=False)
        et = run_energy_table(te, {n: f(te) for n, f in power_fns.items()})
        for n in power_fns:
            results[n]["test_energy"] = energy_summary(et, n)
        et.to_csv(rep / "energy_test_runs.csv", index=False)
        out["energy_test_runs"] = et
        _plot_energy(et, list(power_fns), rep / "figures" / "energy_test_runs.png")
        atomic_write_json(rep / f"metrics_{task}.json", {"chosen": chosen, "selection": sel_note,
                                                         "models": results})
    return out


def compare_burn_resistance(data, split, cfg) -> dict[str, Any]:
    """Fit burn dengan hambatan pooled vs per-lintasan; bandingkan galat Wh/km per run di VALIDATION."""
    tr = data[data["run_id"].map(split) == "train"]
    va = _rows(data[data["run_id"].map(split) == "val"])
    out = {}
    for mode in ("pooled", "track"):
        try:
            m = train_physics(tr, cfg, mode=mode, n_boot=0)
        except ValueError as e:
            out[mode] = {"error": str(e)}
            continue
        et = run_energy_table(va, {"p": m.predict_power_context(va)})
        out[mode] = {"alpha": m.alpha, "beta": m.beta,
                     "drivetrain_burn": {k: {kk: v[kk] for kk in ("alpha", "beta", "n_segments")}
                                         for k, v in m.drivetrain_burn.items()},
                     "val_energy": energy_summary(et, "p")}
    return out


def train_all(cfg: dict[str, Any]) -> dict[str, Any]:
    data, split, h, manifest = load_processed(cfg)
    train_df = data[data["run_id"].map(split) == "train"]
    physics = train_physics(train_df, cfg)
    art = path(cfg, "artifacts_dir")
    art.mkdir(parents=True, exist_ok=True)
    phys = physics.to_dict() | {
        "dataset_md5": h, "synthetic": bool(manifest.get("synthetic", False)),
        "train_runs": sorted(r for r, v in split.items() if v == "train"),
        "settings_sha256": sha256_obj(cfg["physics"]), "versions": _versions(),
        "units": {"c0": "m/s^2", "c2": "1/m", "alpha": "kg (M/η)", "beta": "W"},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "α = M/η: tanpa massa aktual, efisiensi drivetrain tidak dapat disimpulkan dari α saja",
    }
    atomic_write_json(art / "physics.json", phys)
    rep = path(cfg, "reports_dir")
    cmp_ = compare_burn_resistance(data, split, cfg)
    atomic_write_json(rep / "physics_fit.json", {"chosen_burn_resistance": physics.burn_resistance,
                                                 "fit_report": physics.fit_report,
                                                 "uncertainty": physics.uncertainty,
                                                 "burn_resistance_comparison_val": cmp_,
                                                 "track_coast": physics.track_coast,
                                                 "drivetrain_burn": physics.drivetrain_burn})
    log.info("physics: %s", {k: phys[k] for k in ("c0", "c2", "alpha", "beta")})
    results = {"physics": phys, "physics_comparison": cmp_}
    for task in cfg["tasks"]:
        results[task] = train_task(task, data, split, cfg, h, physics, manifest)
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
    ax.bar(x, et["wh_per_km_measured"], w, label="terukur (VESC + GPS)", color="#333")
    for k, m in enumerate(models, start=1):
        ax.bar(x + k * w, et["wh_per_km_measured"] + et[f"err_wh_per_km_{m}"], w, label=m)
    ax.set_xticks(x + w * len(models) / 2)
    ax.set_xticklabels(et["run_id"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Wh/km run")
    ax.set_title("Run TEST: Wh/km terukur vs prediksi dari jejak kecepatan terukur")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
