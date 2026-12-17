"""Split berbasis RUN (bukan baris), distratifikasi per lintasan.

Baris dari satu run tidak pernah tersebar ke train & test. Tiap lintasan dengan >=3 run
mendapat minimal 1 run val dan 1 run test, supaya evaluasi mencakup semua lintasan.
Bila stratifikasi menghasilkan val/test kosong secara keseluruhan, satu run train dipindahkan
(dari lintasan dengan run train terbanyak) — split kosong tidak pernah dikembalikan diam-diam.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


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

    # jaminan tidak ada split kosong
    for need in ("test", "val"):
        if need in out.values():
            continue
        donors: dict[str, list[str]] = {}
        for r, s in sorted(out.items()):
            if s == "train":
                donors.setdefault(run_tracks[r], []).append(r)
        if sum(len(v) for v in donors.values()) < 2:
            raise ValueError(f"Tidak cukup run train untuk mengisi split {need}")
        t = max(donors, key=lambda k: (len(donors[k]), k))
        out[donors[t][int(rng.integers(len(donors[t])))]] = need
    if "train" not in out.values():
        raise ValueError("Split train kosong")
    return out


def coverage_table(report: pd.DataFrame) -> pd.DataFrame:
    """Jumlah run per lintasan × drivetrain × split (hanya run lolos fitting)."""
    ok = report[report["status"] == "ok"]
    cols = ["track_id", "drivetrain_id", "train", "val", "test", "total", "comparable"]
    if ok.empty:
        return pd.DataFrame(columns=cols)
    t = (ok.pivot_table(index=["track_id", "drivetrain_id"], columns="split", values="run_id",
                        aggfunc="count", fill_value=0)
         .reindex(columns=["train", "val", "test"], fill_value=0))
    t["total"] = t.sum(axis=1)
    t["comparable"] = ok.groupby(["track_id", "drivetrain_id"])["comparable"].apply(
        lambda s: int(s.astype(bool).sum()))
    return t.reset_index()[cols]
