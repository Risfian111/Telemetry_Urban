> **ARSIP HISTORIS — tidak berlaku untuk kode saat ini.**
> Ini README lama di root repo (sebelum revisi 2026-12). Klaimnya (transfer function, 20 duty cycle, A*, 1.671 Wh/km, 43%)
> **tidak dapat direproduksi** dengan data dan kode sekarang dan tidak boleh dikutip sebagai hasil.
> Dokumentasi yang berlaku: `Machine_Learning/README.md`.

<div align="center">

# ⚡ SEM Driveline Optimizer

**Shell Eco-marathon Intelligent Driveline Optimization System**

Combines VESC telemetry analysis, system identification, genetic algorithms, and GPS-based path planning to minimize energy consumption per kilometer.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![VESC](https://img.shields.io/badge/Controller-VESC%20MC75-00B4D8?style=flat-square)](https://vesc-project.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active%20Development-brightgreen?style=flat-square)]()

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Pipeline Architecture](#-pipeline-architecture)
- [Modules](#-modules)
- [Hardware Setup](#-hardware-setup)
- [Data Format](#-data-format)
- [Results](#-results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Roadmap](#-roadmap)

---

## 🔍 Overview

A complete **offline optimization pipeline** for a Shell Eco-marathon urban concept vehicle. The goal is to minimize **Wh/km** energy consumption by computing an optimal throttle profile for a known GPS track, using real VESC telemetry as both the training input and validation source.

The system consists of four stages that feed into each other sequentially:

1. **EDA** — parse raw telemetry, extract KPIs, detect anomalies
2. **System ID** — identify vehicle transfer function from step response
3. **GA Optimizer** — evolve optimal duty cycle profile with TF-based constraints
4. **Path Planner** — build GPS track graph, find minimum-energy route with Dijkstra/A\*

---

## 🏗 Pipeline Architecture

```
Raw VESC Telemetry (.csv)
         │
         ▼
   [ EDA Module ]
   driving modes · KPIs · anomaly detection
         │
         ▼
   [ System Identification ]
   step response → FOPDT transfer function

         G(s) = 37.61 · e^(−0.1s)
                ─────────────────────────
                (0.1s + 1)(2.64s + 1)

         K=37.61  τ_e=0.10s  τ_m=2.64s  L=0.10s
         │
         ▼
   [ Genetic Algorithm ]
   minimize  Wh/km
   s.t.      v_avg ≥ 10 km/h
             v_max ≤ 45 km/h
             smoothness ∝ τ_m
         │
         ▼
   [ Dijkstra / A* Path Planner ]
   GPS graph · min-energy route · per-segment speed limits
         │
         ▼
   VESC duty_cycle lookup table
   + IMC PID correction  (Kp=0.025, Ti=2.64s)
```

---

## 📦 Modules

### 1. Telemetry EDA

> **File:** `modules/eda/telemetry_eda.py` · **Dashboard:** `dashboards/telemetry_eda.html`

Parses raw VESC MC75 `.csv` logs and produces a full exploratory analysis with interactive charts.

**Session 2 Key Metrics**

| Metric | Value |
|---|---|
| Duration | 21.2 min |
| Distance | 1,081 m |
| Peak speed | 35.9 km/h |
| Peak power | 809 W |
| Avg active power | 543 W |
| Max MOSFET temp | 34.3 °C |
| GPS fix | ✅ Active (hAcc 1.5–6.0 m) |

**Driving Mode Segmentation** (auto-detected)

| Mode | Share |
|---|---|
| Stopped | 86% |
| Accelerating | 13% |
| Coasting / Idle | 1% |

**Detected Anomalies**
- `battery_level` starts at `0`, jumps to `0.423` at sample 2 → BMS/VESC init delay, discard first 2 rows
- `gnss_posTime = -1` in Session 1 → GPS module not locked, all lat/lon = 0

---

### 2. Transfer Function Identification

> **File:** `modules/sysid/transfer_function.py` · **Dashboard:** `dashboards/transfer_function.html`

Identifies the vehicle plant model from step-response acceleration events using the **two-point method** on a First Order Plus Dead Time (FOPDT) model.

**Identified Plant Model**

$$G(s) = \frac{37.61 \cdot e^{-0.1s}}{(0.1s + 1)(2.64s + 1)}$$

| Parameter | Value | Physical Meaning |
|---|---|---|
| K | 37.61 m/s | DC gain — steady-state speed at duty = 1.0 |
| τ_e | 0.10 s | Electrical time constant (motor + ESC) |
| τ_m | 2.64 s | Mechanical time constant (vehicle inertia) |
| L | 0.10 s | Transport / sensor delay |
| L / τ_m | 0.076 | Controllability ratio — excellent (< 0.3) |

**Subsystems**

| Block | Transfer Function | I/O |
|---|---|---|
| Electrical | `G_e(s) = 27291 / (0.1s + 1)` | duty → ERPM |
| Mechanical | `G_m(s) = 37.61·e^(−0.1s) / (2.64s+1)` | duty → m/s |

**PID Tuning Results**

| Method | Kp | Ki | Kd | Notes |
|---|---|---|---|---|
| ZN — P only | 0.3515 | — | — | Steady-state error |
| ZN — PI | 0.3164 | 0.4745 | — | Slight overshoot |
| ZN — PID | 0.4218 | 1.0545 | 0.0422 | ~25% overshoot |
| **IMC ⭐** | **0.0247** | **0.0093** | **—** | **Recommended — smooth, model-based** |

---

### 3. Genetic Algorithm Optimizer

> **File:** `modules/optimizer/genetic_algorithm.py` · **Dashboard:** `dashboards/ga_optimizer.html`

Optimizes a throttle profile (sequence of duty cycle values over one lap) to minimize Wh/km, with vehicle dynamics enforced via the identified transfer function.

**Problem Formulation**

| | |
|---|---|
| **Decision variable** | `x[i]` — duty cycle for segment i, range [0, 1] |
| **Objective** | minimize `Wh_total / distance_km` |
| **Constraint 1** | `v_avg(x) ≥ 10.0 km/h` (SEM minimum speed rule) |
| **Constraint 2** | `v_max(x) ≤ 45.0 km/h` (SEM urban track limit) |
| **Constraint 3** | `|x[i] − x[i−1]|` smooth (derived from τ_m = 2.64 s) |

Fitness function with penalty method:

```
F(x) = Wh/km
     + 500 · max(0, v_min − v_avg)²
     + 200 · max(0, v_max − v_lim)²
     + 3.0 · Σ (Δx_i)²
```

**GA Configuration**

| Parameter | Value |
|---|---|
| Chromosome (N_GENES) | 20 segments |
| Segment duration | 10 s each (200 s total) |
| Population size | 60 |
| Generations | 100 |
| Selection | Tournament (k = 5) |
| Crossover | Uniform + single-point |
| Mutation | rate = 0.15, σ = 0.10 |
| Elitism | 4 individuals |

**Strategy Comparison**

| Strategy | Wh/km | v_avg | v_max | Feasible |
|---|---|---|---|---|
| Constant 30% duty | 2.935 | 88.9 km/h | 99.4 km/h | ❌ |
| Constant 50% duty | 4.891 | 88.9 km/h | 99.4 km/h | ❌ |
| Manual pulse-glide | 4.763 | 40.5 km/h | 99.4 km/h | ❌ |
| **GA Optimized** | **1.671** | **10.2 km/h** | **37.3 km/h** | **✅** |

> **43% improvement** vs constant 30% baseline. GA converges to sustained low-throttle (duty ≈ 0.05–0.10) — physically sensible given τ_m = 2.64 s and 10 s segment duration.

**Vehicle Simulator (core)**

```python
def simulate(chromosome, dt=0.5, K=37.61, tau_e=0.10, tau_m=2.64, L=0.10):
    """
    Euler integration of identified FOPDT plant.
    dx1/dt = (K·u_delayed − x1) / tau_e   # electrical state
    dx2/dt = (x1 − x2)         / tau_m   # speed (m/s)
    """
    delay_buf = [0.0] * max(1, int(L / dt))
    x1 = x2 = 0.0
    for u in chromosome:
        for _ in range(steps_per_gene):
            delay_buf.append(u)
            u_d = delay_buf.pop(0)
            x1 = max(0, min(50, x1 + (K*u_d - x1)/tau_e * dt))
            x2 = max(0, min(50, x2 + (x1 - x2)/tau_m * dt))
```

---

### 4. Dijkstra / A\* Path Planner

> **File:** `modules/pathplanner/dijkstra_astar.py` · **Dashboard:** `dashboards/track_pathfinder.html`

Builds a weighted graph from GPS track data and finds the minimum-energy route around the circuit using Dijkstra and A\*.

**GPS Data Quality (Session 2)**

| Metric | Value |
|---|---|
| Valid GPS rows | 15,054 / 15,063 (99.9%) |
| Unique fixes | 1,273 |
| Update rate | ~1 Hz |
| Horizontal accuracy | 1.5 – 6.0 m |
| Location | Surabaya, East Java |
| Laps detected | 6 |

**Track Graph**

| Metric | Value |
|---|---|
| Lap distance | 1,495.6 m |
| Graph nodes | 113 (spacing ~13 m) |
| Graph edges | 112 |
| Sharp corners (> 15°) | 7 |
| Uphills (grade > 2%) | 20 |
| Elevation range | 32 – 41 m |
| A\* energy estimate | 7.65 Wh / lap |
| A\* efficiency | 5.11 Wh / km |

**Energy Cost Model per Edge**

```python
F_roll  = Crr * m * g                    # rolling resistance
F_drag  = 0.5 * rho * Cd_A * v**2       # aerodynamic drag
F_grade = m * g * grade                  # gravitational (uphill positive)

energy_Wh = (F_roll + F_drag + max(0, F_grade)) * dist / 3600
```

> Parameters: `m = 80 kg`, `Crr = 0.005`, `Cd_A = 0.15 m²`, `rho = 1.2 kg/m³`

**A\* Heuristic (admissible)**

```python
def h(node, goal):
    h_per_m = Crr * m * g / 3600        # minimum Wh/m (pure rolling)
    return haversine(node, goal) * h_per_m
```

---

## 🔧 Hardware Setup

```
Battery (60V LiPo)
     │
     ▼
VESC MC75 ──── UART ──── GPS Module (u-blox, 1 Hz)
     │
     ▼
BLDC Motor → Drivetrain → Rear Wheel

Logging: VESC Tool (USB) → .csv export (55 columns, ~125 ms interval)
```

**Enabling GPS in VESC Tool**

1. `App Settings → GNSS` — enable, set UART port + baud rate to match GPS module
2. `App Settings → IMU` — enable for roll / pitch / yaw
3. Power on **5–10 min before** session for GPS cold-start fix
4. Confirm: `gnss_posTime > 0` and `gnss_lat ≠ 0.0` before starting

---

## 📊 Data Format

VESC MC75 exports semicolon-delimited `.csv` with 55 columns at ~125 ms intervals.

| Column | Unit | Description |
|---|---|---|
| `ms_today` | ms | Timestamp |
| `erpm` | ERPM | Electrical RPM |
| `duty_cycle` | — | Throttle duty [−1, 1] |
| `speed_meters_per_sec` | m/s | Wheel speed |
| `tacho_meters` | m | Cumulative odometer |
| `current_in` | A | Battery current draw |
| `watt_hours_used` | Wh | Cumulative energy used |
| `input_voltage` | V | Battery voltage |
| `temp_mos_max` | °C | Peak MOSFET temperature |
| `gnss_lat` | deg | GPS latitude |
| `gnss_lon` | deg | GPS longitude |
| `gnss_alt` | m | GPS altitude |
| `gnss_hAcc` | m | Horizontal accuracy (< 10 m = good fix) |
| `gnss_posTime` | ms | GPS fix timestamp (−1 = no fix) |

---

## 📈 Results

**Final output of the full pipeline:**

| | |
|---|---|
| Input | Raw VESC telemetry, 6 laps, Surabaya track |
| Output | `duty_cycle[20]` lookup table + PID layer |
| Best efficiency | **1.671 Wh/km** |
| v_avg | 10.2 km/h ✅ |
| v_max | 37.3 km/h ✅ |

**Optimal Chromosome**

```
Gene:  [ 1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19  20]
Duty:  [.08 .00 .04 .00 .08 .10 .05 .01 .01 .00 .01 .01 .03 .00 .00 .04 .01 .05 .08 .01]
```

**VESC Integration (pseudo-code)**

```python
PROFILE  = [0.082, 0.000, 0.040, ...]   # 20 genes from GA
SEG_DUR  = 10.0                          # seconds per segment
Kp, Ti   = 0.0247, 2.644                # IMC PID parameters

lap_start = time.time()
integral  = 0.0

while racing:
    seg      = int((time.time() - lap_start) / SEG_DUR) % 20
    setpoint = PROFILE[seg] * 37.61          # m/s target from GA profile
    error    = setpoint - vesc.get_speed()
    integral += error / Ti
    duty     = Kp * (error + integral)
    vesc.set_duty(max(0.0, min(1.0, duty)))
```

---

## 🚀 Installation

```bash
git clone https://github.com/Risfian111/Telemetry_Urban.git
cd Telemetry_Urban

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt`

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
scipy>=1.10
```

---

## 💻 Usage

```bash
# 1. EDA
python modules/eda/telemetry_eda.py \
    --input data/raw/2026-02-22_01-25-41.csv

# 2. Transfer function identification
python modules/sysid/transfer_function.py \
    --input data/raw/351_GBT_MC75.csv

# 3. GA optimization
python modules/optimizer/genetic_algorithm.py \
    --tf-params data/processed/tf_results.json \
    --v-min 10 --v-max 45 \
    --generations 100 --pop 60

# 4. Path planning
python modules/pathplanner/dijkstra_astar.py \
    --input data/raw/2026-02-22_01-25-41.csv \
    --node-spacing 10 --algorithm astar
```

All dashboards are **standalone HTML files** — open directly in any browser, no server needed:

| File | Contents |
|---|---|
| `dashboards/telemetry_eda.html` | Time-series, energy, driving modes, KPI cards |
| `dashboards/transfer_function.html` | Bode plot, step response fit, PID table, closed-loop sim |
| `dashboards/ga_optimizer.html` | Convergence, chromosome viewer, strategy comparison |
| `dashboards/track_pathfinder.html` | GPS canvas map (zoom/pan/hover), speed & elevation profile |

---

## 🗺 Roadmap

- [x] VESC telemetry parser & EDA dashboard
- [x] Transfer function identification (FOPDT, two-point method)
- [x] PID tuning — IMC, Ziegler-Nichols
- [x] GA throttle optimizer with TF-based vehicle simulator
- [x] GPS track extraction & lap detection
- [x] Graph construction — Haversine + elevation + curvature
- [x] Dijkstra & A\* pathfinding (minimum energy)
- [x] Interactive HTML dashboards (no external CDN dependencies)
- [ ] Integrate A\* per-segment speed limits into GA constraints
- [ ] NSGA-II multi-objective (Wh/km + thermal + battery SoH)
- [ ] IMU integration (roll/pitch/yaw) for cornering dynamics
- [ ] Online replanning with live GPS feed
- [ ] VESC firmware integration — CAN bus duty lookup table
- [ ] Neural network surrogate for faster GA fitness evaluation

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
<sub>Built for Shell Eco-marathon · VESC MC75 · Surabaya, Indonesia 🇮🇩</sub>
</div>
