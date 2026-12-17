"""Spesifikasi lomba + skenario + batas kendaraan, dengan SUMBER tiap parameter.

Aturan resolusi:
- Parameter dibaca dari competition_rules.yaml (rulebook) dan track.yaml (asumsi tim).
- Jika keduanya mengisi parameter yang sama dengan nilai berbeda → ConfigError (tak dipilih diam-diam).
- Batas waktu efektif = min(batas waktu eksplisit, jarak / kecepatan rata-rata minimum) dari yang tersedia.
  Kecepatan rata-rata LOMBA = jarak / waktu total (termasuk start, berhenti, overhead), BUKAN rata-rata bergerak.
- Validasi dilakukan SEBELUM optimasi: konfigurasi tanpa irisan layak ditolak dengan pesan jelas.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


class ConfigError(ValueError):
    """Konfigurasi lomba/kendaraan/strategi tidak valid atau saling bertentangan."""


def _num(x: Any, name: str) -> float | None:
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ConfigError(f"{name}: harus angka, dapat {x!r}")
    if not math.isfinite(float(x)):
        raise ConfigError(f"{name}: harus finite, dapat {x!r}")
    return float(x)


def _pick(name: str, candidates: list[tuple[str, Any]]) -> tuple[float | None, str | None]:
    vals = [(src, _num(v, f"{name} ({src})")) for src, v in candidates if v is not None]
    if not vals:
        return None, None
    first_src, first = vals[0]
    for src, v in vals[1:]:
        if abs(v - first) > 1e-9 * max(1.0, abs(first)):
            raise ConfigError(f"Konflik parameter '{name}': {first_src}={first} vs {src}={v}. "
                              f"Hapus salah satu atau samakan nilainya.")
    return first, " = ".join(s for s, _ in vals)


@dataclass
class RaceSpec:
    lap_length_m: float
    laps: int
    distance_m: float
    time_limit_s: float                  # batas waktu efektif (total, termasuk overhead)
    time_limit_basis: str
    min_avg_speed_mps: float | None
    max_time_s: float | None
    max_speed_mps: float | None
    start_overhead_s: float = 0.0
    stops: int = 0
    stop_time_s: float = 0.0
    time_margin_s: float = 0.0
    gps_latency_s: float = 0.0
    driver_reaction_s: float = 0.0
    nominal_voltage_v: float = 58.5
    min_voltage_v: float | None = None
    max_battery_current_a: float | None = None
    max_motor_current_a: float | None = None
    rules_verified: bool = False
    track_verified: bool = False
    sources: dict[str, str] = field(default_factory=dict)

    @property
    def delay_s(self) -> float:
        """Total keterlambatan aksi driver relatif ambang (latensi GPS + reaksi)."""
        return self.gps_latency_s + self.driver_reaction_s

    @property
    def overhead_s(self) -> float:
        return self.start_overhead_s + self.stops * self.stop_time_s

    @property
    def drive_time_budget_s(self) -> float:
        """Waktu yang tersedia untuk bergerak di lintasan (setelah overhead & margin)."""
        return self.time_limit_s - self.overhead_s - self.time_margin_s

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(delay_s=self.delay_s, overhead_s=self.overhead_s, drive_time_budget_s=self.drive_time_budget_s,
                 required_avg_drive_speed_mps=self.distance_m / self.drive_time_budget_s)
        return d


def build_race_spec(track_cfg: dict[str, Any], rules_cfg: dict[str, Any] | None = None) -> RaceSpec:
    rules = (rules_cfg or {}).get("competition", {}) or {}
    safety = rules.get("safety_constraints", {}) or {}
    t = track_cfg.get("track", {}) or {}
    race = track_cfg.get("race", {}) or {}
    sc = track_cfg.get("scenario", {}) or {}
    veh = track_cfg.get("vehicle", {}) or {}
    R, T = "competition_rules.yaml", "track.yaml"
    src: dict[str, str] = {}

    def pick(name, rule_val, track_val):
        v, s = _pick(name, [(R, rule_val), (T, track_val)])
        if s:
            src[name] = s
        return v

    lap = pick("lap_length_m", rules.get("track_length_m"), t.get("lap_length_m"))
    laps = pick("laps", rules.get("laps_required"), t.get("laps"))
    max_time = pick("max_time_s", rules.get("maximum_time_s"), race.get("max_time_s"))
    min_avg = pick("min_avg_speed_mps", rules.get("minimum_average_speed_mps"), race.get("min_avg_speed_mps"))
    vmax = pick("max_speed_mps", rules.get("max_speed_mps"), race.get("max_speed_mps"))
    i_bat = pick("max_battery_current_a", safety.get("max_battery_current_a"), veh.get("max_battery_current_a"))
    i_mot = pick("max_motor_current_a", safety.get("max_motor_current_a"), veh.get("max_motor_current_a"))
    v_min = pick("min_voltage_v", safety.get("min_battery_voltage_v"), veh.get("min_voltage_v"))

    if lap is None or laps is None:
        raise ConfigError("Panjang lap dan jumlah lap wajib diisi (rulebook atau track.yaml)")
    if lap <= 0:
        raise ConfigError(f"lap_length_m harus > 0, dapat {lap}")
    if laps < 1 or abs(laps - round(laps)) > 1e-9:
        raise ConfigError(f"laps harus bilangan bulat >= 1, dapat {laps}")
    laps_i = int(round(laps))
    distance = lap * laps_i

    limits = []
    if max_time is not None:
        if max_time <= 0:
            raise ConfigError(f"max_time_s harus > 0, dapat {max_time}")
        limits.append((max_time, "max_time_s"))
    if min_avg is not None:
        if min_avg <= 0:
            raise ConfigError(f"min_avg_speed_mps harus > 0, dapat {min_avg}")
        limits.append((distance / min_avg, "distance / min_avg_speed_mps"))
    if not limits:
        raise ConfigError("Tidak ada batas waktu: isi maximum_time_s atau minimum_average_speed_mps")
    time_limit, basis = min(limits)

    scen = {}
    for k in ("start_overhead_s", "stop_time_s", "time_margin_s", "gps_latency_s", "driver_reaction_s"):
        v = _num(sc.get(k, 0.0) or 0.0, f"scenario.{k}")
        if v < 0:
            raise ConfigError(f"scenario.{k} tidak boleh negatif ({v})")
        scen[k] = v
    stops = _num(sc.get("stops", 0) or 0, "scenario.stops")
    if stops < 0 or abs(stops - round(stops)) > 1e-9:
        raise ConfigError(f"scenario.stops harus bilangan bulat >= 0, dapat {stops}")
    v_nom = _num(veh.get("nominal_voltage_v"), "vehicle.nominal_voltage_v")
    if v_nom is None or v_nom <= 0:
        raise ConfigError("vehicle.nominal_voltage_v wajib > 0 (konversi daya → arus tampilan)")
    for name, v in (("max_speed_mps", vmax), ("max_battery_current_a", i_bat),
                    ("max_motor_current_a", i_mot), ("min_voltage_v", v_min)):
        if v is not None and v <= 0:
            raise ConfigError(f"{name} harus > 0, dapat {v}")

    spec = RaceSpec(lap_length_m=lap, laps=laps_i, distance_m=distance, time_limit_s=time_limit,
                    time_limit_basis=basis, min_avg_speed_mps=min_avg, max_time_s=max_time, max_speed_mps=vmax,
                    stops=int(round(stops)), nominal_voltage_v=v_nom, min_voltage_v=v_min,
                    max_battery_current_a=i_bat, max_motor_current_a=i_mot,
                    rules_verified=bool((rules_cfg or {}).get("status", {}).get("verified", False)),
                    track_verified=bool(track_cfg.get("status", {}).get("verified", False)),
                    sources=src, **scen)
    if spec.drive_time_budget_s <= 0:
        raise ConfigError(f"Waktu tersisa untuk bergerak ≤ 0 (batas {time_limit:.1f} s − overhead "
                          f"{spec.overhead_s:.1f} s − margin {spec.time_margin_s:.1f} s)")
    need = distance / spec.drive_time_budget_s
    if vmax is not None and need >= vmax:
        raise ConfigError(f"Tidak ada irisan layak: kecepatan rata-rata yang dibutuhkan {need:.2f} m/s "
                          f">= kecepatan maksimum {vmax:.2f} m/s")
    return spec
