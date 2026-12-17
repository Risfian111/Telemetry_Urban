import numpy as np
import pytest

from src.data.ingest import build_dataset
from src.models.physics import PhysicsPowerModel
from src.models.registry import make_model
from src.optimization.strategy import Bounds, Simulator, genetic_search, grid_search, objective
from tests.conftest import TRUE


@pytest.fixture
def dataset(raw_dir, cfg):
    data, _ = build_dataset(cfg, raw_dir, {})
    return data


@pytest.fixture
def physics(dataset):
    return PhysicsPowerModel().fit(dataset, 2.0, 4.0)


def test_physics_recovers_known_parameters(physics):
    # Data sintetis dibangkitkan dari TRUE; fit harus menemukannya kembali (toleransi noise GPS)
    assert physics.c0 == pytest.approx(TRUE["c0"], rel=0.25)
    assert physics.c2 == pytest.approx(TRUE["c2"], rel=0.5, abs=2e-4)
    assert physics.alpha == pytest.approx(TRUE["alpha"], rel=0.15)
    assert physics.beta == pytest.approx(TRUE["beta"], rel=0.25)


def test_physics_roundtrip(physics):
    again = PhysicsPowerModel.from_dict(physics.to_dict())
    v, a = np.array([5.0, 7.0]), np.array([0.3, -0.1])
    assert np.allclose(again.predict_power(v, a), physics.predict_power(v, a))


def test_physics_energy_on_run(dataset, physics):
    g = dataset[dataset.run_id == dataset.run_id.iloc[0]]
    p = physics.predict_power(g.speed_mps, g.accel_mps2)
    e_pred, e_true = (p * g.dt_s).sum(), (g.power_in_w * g.dt_s).sum()
    assert abs(e_pred - e_true) / e_true < 0.15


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


def _true_physics():
    return PhysicsPowerModel(c0=TRUE["c0"], c2=TRUE["c2"], alpha=TRUE["alpha"], beta=TRUE["beta"],
                             burn_power_range_w=(300.0, 600.0), accel_max_mps2=1.0)


def test_coast_analytic_matches_numeric():
    sim = Simulator(_true_physics(), None)
    t, d = sim._coast(8.0, 5.0)
    v, tt, dd, dt = 8.0, 0.0, 0.0, 1e-3
    while v > 5.0:
        a = -(TRUE["c0"] + TRUE["c2"] * v * v)
        dd += v * dt
        v += a * dt
        tt += dt
    assert t == pytest.approx(tt, rel=1e-2) and d == pytest.approx(dd, rel=1e-2)


def test_burn_infeasible_when_power_too_low():
    sim = Simulator(_true_physics(), None)
    r = sim.pulse_and_glide(6.0, 8.0, TRUE["beta"] + 10, 5000)
    assert not r.feasible


def test_pulse_glide_beats_constant_speed_with_fixed_loss():
    sim = Simulator(_true_physics(), None)
    pg = sim.pulse_and_glide(5.5, 7.5, 600, 10_000)
    cs = sim.constant_speed(pg.avg_speed, 600, 10_000)
    assert pg.feasible and cs.feasible
    assert pg.wh_per_km < cs.wh_per_km


def test_ga_respects_constraint_and_matches_grid():
    sim = Simulator(_true_physics(), None)
    b = Bounds(np.array([3.0, 5.0, 300.0]), np.array([9.0, 11.0, 600.0]), 1.5)
    best, hist = genetic_search(sim, b, 10_000, 6.5, population=30, generations=25,
                                mutation_rate=0.25, elite=2, seed=1)
    f, r = objective(sim, best, 10_000, 6.5)
    assert r.feasible and r.avg_speed >= 6.5 - 1e-6
    assert best[1] - best[0] >= 1.5 - 1e-9
    assert hist[-1] <= hist[0]
    _, g_f = grid_search(sim, b, 10_000, 6.5, n=12)
    assert f <= g_f + 0.05                         # GA tidak lebih buruk dari brute force kasar


def test_drivetrain_specific_burn_params(dataset, physics):
    # erpm sintetis = 700·v → semua run masuk ratio_700 dan mendapat α/β sendiri
    assert set(dataset["drivetrain_id"]) == {"ratio_700"}
    assert "ratio_700" in physics.drivetrain_burn
    m = physics.for_drivetrain("ratio_700")
    assert m.alpha == pytest.approx(physics.drivetrain_burn["ratio_700"]["alpha"])
    assert physics.for_drivetrain("tidak_ada") is physics
    ctx = physics.predict_power_context(dataset)
    assert ctx.shape == (len(dataset),) and np.all(ctx >= 0)
