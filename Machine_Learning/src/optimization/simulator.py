"""Simulator pulse-and-glide sampai GARIS FINIS, di atas model fisika.

Fase:
    start  : burn dari diam ke v_high (lalu lanjut burn selama `delay_s` = latensi + reaksi driver)
    siklus : coast ke v_low (+ coast selama delay_s) → burn ke v_high (+ burn selama delay_s)
Burn diintegrasikan RK4 dengan langkah dt; langkah terakhir dipotong agar TEPAT di ambang/garis finis.
Coast dihitung analitik dari dv/dt = −(c0 + c2·v²) (juga untuk c0 = 0 atau c2 = 0).
Siklus identik setelah start → siklus penuh dijumlahkan, sisa siklus sampai finis disimulasikan fisik.

Asumsi: lintasan datar, tanpa rem/tikungan, start dari diam sekali. Hasil = PREDIKSI MODEL.
Jika simulasi gagal, energi/waktu = None (tidak ada angka fisik palsu); alasannya di reason_code.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from src.models.physics import PhysicsPowerModel, check_physical

V_EPS = 0.3             # m/s — batas bawah v untuk a = P/(α·v) saat start dari diam
A_MIN = 1e-3            # m/s² — akselerasi di bawah ini = tidak ada progres
MAX_STEPS = 2_000_000


class PhysicsError(ValueError):
    """Parameter fisika tidak valid untuk simulasi."""


@dataclass
class SimResult:
    feasible: bool
    distance_m: float
    reason_code: str = ""
    reason: str = ""
    energy_wh: float | None = None
    drive_time_s: float | None = None          # dari start sampai garis finis (tanpa overhead)
    v_peak_mps: float | None = None            # kecepatan puncak siklus (termasuk keterlambatan driver)
    v_trough_mps: float | None = None          # kecepatan terendah siklus
    n_full_cycles: int = 0
    finish_phase: str = ""
    burn_s_per_cycle: float | None = None
    coast_s_per_cycle: float | None = None
    cycle_distance_m: float | None = None

    @property
    def wh_per_km(self) -> float | None:
        if not self.feasible or self.energy_wh is None or self.distance_m <= 0:
            return None
        return self.energy_wh / (self.distance_m / 1000.0)

    @property
    def avg_drive_speed_mps(self) -> float | None:
        if not self.feasible or not self.drive_time_s:
            return None
        return self.distance_m / self.drive_time_s

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["wh_per_km"] = self.wh_per_km
        d["avg_drive_speed_mps"] = self.avg_drive_speed_mps
        return d


class _Fail(Exception):
    def __init__(self, code: str, msg: str):
        super().__init__(msg)
        self.code, self.msg = code, msg


class _Finish(Exception):
    def __init__(self, v, d, t, e):
        super().__init__("finish")
        self.state = (v, d, t, e)


class Simulator:
    def __init__(self, ph: PhysicsPowerModel, track: str | None, dt: float = 0.05, delay_s: float = 0.0):
        self.ph, self.track = ph, track
        self.c0, self.c2 = (float(x) for x in ph.coast_params(track))
        self.alpha, self.beta = float(ph.alpha), float(ph.beta)
        bad = check_physical(self.c0, self.c2, self.alpha, self.beta)
        if bad:
            raise PhysicsError(f"parameter fisika tidak valid: {bad}")
        a_max = ph.accel_max_mps2
        if a_max is not None and math.isfinite(a_max):
            if a_max <= 0:
                raise PhysicsError(f"accel_max_mps2 harus > 0, dapat {a_max}")
            self.a_max: float | None = float(a_max)
        else:
            self.a_max = None
        if not (math.isfinite(dt) and 0 < dt <= 1.0):
            raise PhysicsError(f"dt harus di (0, 1] s, dapat {dt}")
        if not (math.isfinite(delay_s) and delay_s >= 0):
            raise PhysicsError(f"delay_s harus >= 0, dapat {delay_s}")
        self.dt, self.delay_s = float(dt), float(delay_s)

    # ------------------------------------------------------------ dinamika burn
    def _r(self, v: float) -> float:
        return self.c0 + self.c2 * v * v

    def _f(self, v: float, P: float) -> tuple[float, float]:
        """(akselerasi, daya baterai) saat burn dengan perintah daya P."""
        vv = max(v, V_EPS)
        a = (P - self.beta) / (self.alpha * vv) - self._r(vv)
        if self.a_max is not None and a > self.a_max:          # batas traksi/arus → daya terpakai lebih kecil
            return self.a_max, self.alpha * (self.a_max + self._r(vv)) * vv + self.beta
        return a, P

    def _rk4(self, v: float, h: float, P: float) -> tuple[float, float, float]:
        a1, p1 = self._f(v, P)
        v2 = v + h / 2 * a1
        a2, p2 = self._f(v2, P)
        v3 = v + h / 2 * a2
        a3, p3 = self._f(v3, P)
        v4 = v + h * a3
        a4, p4 = self._f(v4, P)
        return (h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), h / 6 * (v + 2 * v2 + 2 * v3 + v4),
                h / 6 * (p1 + 2 * p2 + 2 * p3 + p4))

    def _finish_in_step(self, v, d, t, E, h, P, d_rem):
        """Garis finis jatuh di dalam langkah h: cari sub-langkah dengan bisection pada jarak."""
        lo, hi = 0.0, h
        for _ in range(50):
            mid = (lo + hi) / 2
            if d + self._rk4(v, mid, P)[1] < d_rem:
                lo = mid
            else:
                hi = mid
        dv, dd, dE = self._rk4(v, hi, P)
        raise _Finish(v + dv, d_rem, t + hi, E + dE)

    def _burn_until(self, v, v_target, P, d, t, E, d_rem):
        if self._f(v_target, P)[0] <= A_MIN:
            raise _Fail("NO_REACH", f"daya burn {P:.1f} W tidak cukup mencapai {v_target:.3f} m/s "
                                    f"(α={self.alpha:.1f} kg, β={self.beta:.1f} W, hambatan c0={self.c0:.4f} c2={self.c2:.6f})")
        steps = 0
        while v < v_target - 1e-9:
            a, _ = self._f(v, P)
            h = self.dt
            final = v + a * h >= v_target
            if final:
                h = (v_target - v) / a
                for _ in range(3):                              # Newton pada h agar mendarat di v_target
                    dv = self._rk4(v, h, P)[0]
                    a_end, _ = self._f(v + dv, P)
                    h = max(h + (v_target - (v + dv)) / a_end, 1e-9)
            dv, dd, dE = self._rk4(v, h, P)
            if d + dd >= d_rem:
                self._finish_in_step(v, d, t, E, h, P, d_rem)
            v, d, t, E = (v_target if final else v + dv), d + dd, t + h, E + dE
            steps += 1
            if steps > MAX_STEPS:
                raise _Fail("NO_PROGRESS", "burn tidak konvergen")
        return v, d, t, E

    def _burn_for(self, v, tau, P, d, t, E, d_rem):
        left = tau
        while left > 1e-12:
            h = min(self.dt, left)
            dv, dd, dE = self._rk4(v, h, P)
            if d + dd >= d_rem:
                self._finish_in_step(v, d, t, E, h, P, d_rem)
            v, d, t, E, left = v + dv, d + dd, t + h, E + dE, left - h
        return v, d, t, E

    # ------------------------------------------------------------ coast analitik
    def coast_time(self, v0: float, v1: float) -> float:
        c0, c2 = self.c0, self.c2
        if v1 >= v0:
            return 0.0
        if c2 <= 0:
            return (v0 - v1) / c0
        if c0 <= 0:
            return (1.0 / v1 - 1.0 / v0) / c2
        s, k = math.sqrt(c2 / c0), math.sqrt(c0 * c2)
        return (math.atan(v0 * s) - math.atan(v1 * s)) / k

    def coast_distance(self, v0: float, v1: float) -> float:
        c0, c2 = self.c0, self.c2
        if v1 >= v0:
            return 0.0
        if c2 <= 0:
            return (v0 * v0 - v1 * v1) / (2 * c0)
        return math.log((c0 + c2 * v0 * v0) / (c0 + c2 * v1 * v1)) / (2 * c2)

    def _coast_v_after_distance(self, v0: float, dist: float) -> float | None:
        c0, c2 = self.c0, self.c2
        if c2 <= 0:
            v2 = v0 * v0 - 2 * c0 * dist
        else:
            v2 = ((c0 + c2 * v0 * v0) * math.exp(-2 * c2 * dist) - c0) / c2
        return math.sqrt(v2) if v2 > 0 else None

    def _coast_v_after_time(self, v0: float, tau: float) -> float | None:
        c0, c2 = self.c0, self.c2
        if c2 <= 0:
            v = v0 - c0 * tau
        elif c0 <= 0:
            v = v0 / (1 + c2 * v0 * tau)
        else:
            s, k = math.sqrt(c2 / c0), math.sqrt(c0 * c2)
            phi = math.atan(v0 * s) - k * tau
            v = math.tan(phi) / s if phi > 0 else 0.0
        return v if v > 1e-9 else None

    def _coast_to(self, v, v1, d, t, E, d_rem):
        dist = self.coast_distance(v, v1)
        if d + dist >= d_rem:
            vf = self._coast_v_after_distance(v, d_rem - d)
            raise _Finish(vf, d_rem, t + self.coast_time(v, vf), E)
        return v1, d + dist, t + self.coast_time(v, v1), E

    def _coast_for(self, v, tau, d, t, E, d_rem):
        if tau <= 0:
            return v, d, t, E
        v1 = self._coast_v_after_time(v, tau)
        if v1 is None:
            raise _Fail("STALL", f"kendaraan berhenti saat menunggu reaksi driver ({tau:.2f} s) dari {v:.2f} m/s")
        return self._coast_to(v, v1, d, t, E, d_rem)

    # ------------------------------------------------------------ simulasi lomba
    def _cycle(self, v, P, v_low, v_high, d, t, E, d_rem, info):
        t0 = t
        v, d, t, E = self._coast_to(v, v_low, d, t, E, d_rem)
        v, d, t, E = self._coast_for(v, self.delay_s, d, t, E, d_rem)
        info["v_trough"] = v
        info["coast_s"] = t - t0
        t1 = t
        v, d, t, E = self._burn_until(v, v_high, P, d, t, E, d_rem)
        v, d, t, E = self._burn_for(v, self.delay_s, P, d, t, E, d_rem)
        info["burn_s"] = t - t1
        return v, d, t, E

    def pulse_and_glide(self, v_low: float, v_high: float, P: float, distance_m: float) -> SimResult:
        vals = (v_low, v_high, P, distance_m)
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vals):
            return SimResult(False, float(distance_m) if math.isfinite(distance_m) else 0.0,
                             "INVALID_INPUT", f"input tidak finite: {vals}")
        if not (0 < v_low < v_high) or P <= 0 or distance_m <= 0:
            return SimResult(False, distance_m, "INVALID_INPUT",
                             f"butuh 0 < v_low < v_high, P > 0, jarak > 0 (dapat {vals})")
        D = float(distance_m)
        res = SimResult(False, D)
        info: dict[str, float] = {}
        v = d = t = E = 0.0
        phase = "start_burn"
        try:
            v, d, t, E = self._burn_until(0.0, v_high, P, d, t, E, D)
            v, d, t, E = self._burn_for(v, self.delay_s, P, d, t, E, D)
            v_peak = v
            res.v_peak_mps = v_peak
            # satu siklus "kering" untuk statistik siklus (tanpa garis finis)
            vc, dc, tc, Ec = self._cycle(v_peak, P, v_low, v_high, 0.0, 0.0, 0.0, math.inf, info)
            if dc <= 0:
                raise _Fail("NO_PROGRESS", "siklus tidak menambah jarak")
            if abs(vc - v_peak) > 1e-6 * max(1.0, v_peak):
                raise _Fail("NO_PROGRESS", "siklus tidak periodik (cek parameter)")
            res.burn_s_per_cycle, res.coast_s_per_cycle = info["burn_s"], info["coast_s"]
            res.v_trough_mps, res.cycle_distance_m = info["v_trough"], dc
            n_skip = max(int((D - d) // dc) - 1, 0)
            d, t, E = d + n_skip * dc, t + n_skip * tc, E + n_skip * Ec
            res.n_full_cycles = n_skip
            for _ in range(5):                                   # sisa siklus sampai finis, fisik
                phase = "cycle"
                v, d, t, E = self._cycle(v, P, v_low, v_high, d, t, E, D, {})
                res.n_full_cycles += 1
            raise _Fail("NO_PROGRESS", "tidak mencapai garis finis")
        except _Finish as f:
            v, d, t, E = f.state
            res.feasible, res.energy_wh, res.drive_time_s = True, E / 3600.0, t
            res.finish_phase = phase
            if res.v_peak_mps is None:                          # finis saat start (lintasan sangat pendek)
                res.v_peak_mps = v
            return res
        except _Fail as e:
            res.reason_code, res.reason = e.code, f"{phase}: {e.msg}"
            res.energy_wh = res.drive_time_s = None
            return res

    def constant_speed(self, v: float, P_start: float, distance_m: float) -> SimResult:
        """Baseline: akselerasi ke v pada daya P_start lalu tahan kecepatan konstan (burn terus-menerus)."""
        D = float(distance_m)
        res = SimResult(False, D)
        try:
            vv, d, t, E = self._burn_until(0.0, v, P_start, 0.0, 0.0, 0.0, D)
        except _Finish as f:
            _, _, t, E = f.state
            res.feasible, res.energy_wh, res.drive_time_s, res.finish_phase = True, E / 3600, t, "start_burn"
            return res
        except _Fail as e:
            res.reason_code, res.reason = e.code, e.msg
            return res
        p_cruise = self.alpha * self._r(v) * v + self.beta
        rest = D - d
        res.feasible, res.energy_wh, res.drive_time_s = True, (E + p_cruise * rest / v) / 3600, t + rest / v
        res.finish_phase, res.v_peak_mps = "cruise", v
        return res
