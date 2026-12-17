"""Split berbasis RUN (bukan baris), distratifikasi per lintasan.

Baris dari satu run tidak pernah tersebar ke train & test. Tiap lintasan dengan >=3 run
mendapat minimal 1 run val dan 1 run test, supaya evaluasi mencakup semua lintasan.
"""
from __future__ import annotations

import numpy as np


def split_runs(run_tracks: dict[str, str], seed: int, val_fraction: float,
               test_fraction: float) -> dict[str, str]:
    """run_tracks: {run_id: track_id}. Return {run_id: 'train'|'val'|'test'}."""
    if len(run_tracks) < 3:
        raise ValueError(f"Butuh minimal 3 run untuk train/val/test, ada {len(run_tracks)}")
    rng = np.random.default_rng(seed)
    by_track: dict[str, list[str]] = {}
    for r, t in sorted(run_tracks.items()):
        by_track.setdefault(t, []).append(r)
    out: dict[str, str] = {}
    for t in sorted(by_track):
        runs = by_track[t]
        order = [runs[i] for i in rng.permutation(len(runs))]
        n = len(order)
        if n >= 3:
            n_test = max(1, round(n * test_fraction))
            n_val = max(1, round(n * val_fraction))
        elif n == 2:
            n_test, n_val = 1, 0
        else:
            n_test, n_val = 0, 0
        for i, r in enumerate(order):
            out[r] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out
