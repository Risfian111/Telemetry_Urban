"""Model fisika & ML (identifikasi parameter dari data SINTETIS dengan parameter yang diketahui)."""
import json

import numpy as np
import pytest

from src.data.ingest import build_dataset
from src.models.physics import PhysicsPowerModel, burn_segments, check_physical
from src.models.registry import make_model
from src.synthetic import TRUE


@pytest.fixture
def dataset(raw_dir, cfg):
    data, _ = build_dataset(cfg, raw_dir, {})
    return data


@pytest.fixture
def physics(dataset):
    return PhysicsPowerModel().fit(dataset, 2.0, 4.0, n_boot=8, seed=0)


def test_physics_recovers_known_parameters(physics):
    # Data sintetis dibangkitkan dari TRUE; fit harus menemukannya kembali (toleransi noise GPS)
    assert physics.c0 == pytest.approx(TRUE["c0"], rel=0.25)
    assert physics.c2 == pytest.approx(TRUE["c2"], rel=0.5, abs=2e-4)
    assert physics.alpha == pytest.approx(TRUE["alpha"], rel=0.15)
    assert physics.beta == pytest.approx(TRUE["beta"], rel=0.25)


def test_physics_both_resistance_modes_recover(dataset):
    for mode in ("pooled", "track"):
        m = PhysicsPowerModel().fit(dataset, 2.0, 4.0, burn_resistance=mode)
        assert m.alpha == pytest.approx(TRUE["alpha"], rel=0.15), mode
    assert set(m.fit_report["burn_resistance_comparison"]) == {"pooled", "track"}


def test_physics_uncertainty_bootstrap_by_run(physics):
    u = physics.uncertainty
    assert u["method"] == "bootstrap per run" and u["n_runs"] == 6
    a = u["params"]["alpha"]
    assert a["p5"] <= physics.alpha * 1.05 and a["p95"] >= physics.alpha * 0.95
    assert a["std"] is not None and a["std"] >= 0


def test_physics_roundtrip_json(physics):
    d = json.loads(json.dumps(physics.to_dict()))
    again = PhysicsPowerModel.from_dict(d)
    v, a = np.array([5.0, 7.0]), np.array([0.3, -0.1])
    assert np.allclose(again.predict_power(v, a), physics.predict_power(v, a))


def test_physics_energy_on_run(dataset, physics):
    g = dataset[dataset.run_id == dataset.run_id.iloc[0]]
    p = physics.predict_power(g.speed_mps, g.accel_mps2)
    e_pred, e_true = (p * g.dt_s).sum(), (g.power_in_w * g.dt_s).sum()
    assert abs(e_pred - e_true) / e_true < 0.15


def test_burn_segments_energy_balance_consistent(dataset):
    """E = α·x + β·T harus berlaku per segmen dengan parameter SEBENARNYA (interval yang sama)."""
    seg = burn_segments(dataset, 2.0)
    x = seg["ke"] + TRUE["c0"] * seg["S1"] + TRUE["c2"] * seg["S3"]
    pred = TRUE["alpha"] * x + TRUE["beta"] * seg["T"]
    rel = np.abs(pred - seg["E"]) / seg["E"]
    assert np.median(rel) < 0.05


def test_burn_segments_do_not_cross_gaps(dataset):
    d = dataset.copy()
    r0 = d.run_id.iloc[0]
    n_before = len(burn_segments(d[d.run_id == r0], 2.0))
    g = d[d.run_id == r0].copy()
    drive_rows = g.index[g.phase == "drive"]
    mid = drive_rows[len(drive_rows) // 2]
    g.loc[mid:, "block_id"] += 10_000                                     # putus blok di tengah segmen burn
    g.loc[mid, "dt_s"] = 0.0
    segs = burn_segments(g, 2.0)
    assert len(segs) >= n_before                                          # segmen terbelah, bukan disambung
    assert (segs["T"] > 0).all()


def test_check_physical():
    assert check_physical(0.05, 0.0004, 140, 150) == []
    assert check_physical(0.0, 0.0, 140, 150)
    assert check_physical(0.05, 0.0004, -1, 150)
    assert check_physical(0.05, 0.0004, 140, -5)
    assert check_physical(float("nan"), 0.0004, 140, 150)


@pytest.mark.parametrize("name", ["linear", "hgb", "mlp"])
def test_ml_models_fit_predict_shape(name, cfg):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (2000, 3))
    y = np.c_[3 * X[:, 0] + X[:, 1], X[:, 2] ** 2]
    cfg["models"]["mlp"]["epochs"] = 5
    m = make_model(name, cfg["models"], seed=0).fit(X[:1500], y[:1500], X[1500:], y[1500:])
    p = m.predict(X[1500:])
    assert p.shape == (500, 2)
    if name != "mlp":
        assert np.mean(np.abs(p[:, 0] - y[1500:, 0])) < 0.2


def test_drivetrain_specific_burn_params(dataset, physics):
    # erpm sintetis = 700·v → semua run masuk ratio_700 dan mendapat α/β sendiri
    assert set(dataset["drivetrain_id"]) == {"ratio_700"}
    assert "ratio_700" in physics.drivetrain_burn
    m = physics.for_drivetrain("ratio_700")
    assert m.alpha == pytest.approx(physics.drivetrain_burn["ratio_700"]["alpha"])
    assert physics.for_drivetrain("tidak_ada") is physics
    ctx = physics.predict_power_context(dataset)
    assert ctx.shape == (len(dataset),) and np.all(ctx >= 0)


def test_pipeline_selection_uses_validation_only(raw_dir, cfg, tmp_path):
    """train_all: pemilihan & ambang anomali dari VALIDATION; artefak punya provenance."""
    from src.training.pipeline import run_ingest, train_all
    from src.config import apply_output_root
    apply_output_root(cfg, tmp_path / "out")
    cfg["paths"]["raw_dir"] = str(raw_dir)
    cfg["models"]["mlp"]["epochs"] = 3
    cfg["physics"]["n_bootstrap"] = 3
    run_ingest(cfg)
    res = train_all(cfg)
    meta = json.loads((tmp_path / "out/models/artifacts/motor_current/metadata.json").read_text(encoding="utf-8"))
    assert "VALIDATION" in meta["anomaly"]["method"]
    assert set(meta["anomaly"]["val_runs"]) == set(meta["runs"]["val"])
    assert not set(meta["anomaly"]["val_runs"]) & set(meta["runs"]["test"])
    vs = {n: m["val_score"] for n, m in meta["metrics"].items()}
    assert meta["chosen_model"] == min(vs, key=vs.get)
    bp = res["battery_power"]
    assert "Wh/km per run" in json.loads((tmp_path / "out/reports/metrics_battery_power.json")
                                         .read_text(encoding="utf-8"))["selection"]
    assert {"physics", "physics_ctx"} <= set(bp["metrics"])
    phys = json.loads((tmp_path / "out/models/artifacts/physics.json").read_text(encoding="utf-8"))
    assert phys["dataset_md5"] == meta["dataset_md5"] and phys["train_runs"] == meta["runs"]["train"]
    assert json.loads((tmp_path / "out/data/processed/manifest.json").read_text(encoding="utf-8"))["files"]
