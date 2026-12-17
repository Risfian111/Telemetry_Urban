"""Fixture bersama. Data sintetis dibangkitkan oleh src/synthetic.py (dipakai juga oleh `main.py demo`)."""
from __future__ import annotations

import copy

import pytest

from src.config import load_settings, load_yaml
from src.models.physics import PhysicsPowerModel
from src.synthetic import TRUE, simulate_run, write_vesc_csv  # noqa: F401  (diekspor ke modul tes)

# Parameter fisika ACUAN = physics.json pada commit audit f44eac0 (Pocan + ratio_3300).
# Dipakai untuk tes strategi agar hasil tidak bergantung pada artefak yang bisa dilatih ulang.
REF_PHYSICS = {
    "c0": 0.0650657701937799, "c2": 0.0002521093838348289, "alpha": 133.93648546485997,
    "beta": 157.5423048219555, "accel_max_mps2": 1.247196138819862,
    "burn_power_range_w": [207.3568, 654.912],
    "track_coast": {"pocan": {"c0": 0.05419647159427895, "c2": 0.00040546871489940294, "n_points": 6917}},
    "drivetrain_burn": {"ratio_3300": {"alpha": 176.95990423251, "beta": 10.730339291793793, "n_segments": 43,
                                       "runs": [], "burn_power_range_w": [136.489, 662.3896],
                                       "accel_max_mps2": 1.2223989120630883}},
}


@pytest.fixture
def cfg():
    return copy.deepcopy(load_settings())


@pytest.fixture
def track_cfg():
    return copy.deepcopy(load_yaml("track.yaml"))


@pytest.fixture
def rules_cfg():
    return copy.deepcopy(load_yaml("competition_rules.yaml"))


@pytest.fixture
def ref_physics():
    return PhysicsPowerModel.from_dict(copy.deepcopy(REF_PHYSICS))


@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    for i in range(6):
        write_vesc_csv(simulate_run(seed=i, p_burn=420 + 30 * i), d / f"run_{i}.csv")
    return d
