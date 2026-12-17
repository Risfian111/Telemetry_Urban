# ML Telemetri & Strategi — Nogogeni Urban Electric

Untuk: tim Electrical & Propulsion dan driver Nogogeni Urban.

Pipeline untuk log VESC mobil listrik Nogogeni:

1. **ingest**: membersihkan log, memvalidasi waktu dan GPS, menghitung energi dan jarak pada interval yang sama, membuat laporan kualitas per file.
2. **train**: model fisika (hambatan per lintasan, burn per drivetrain, ketidakpastian bootstrap) dan model ML. Model dipilih berdasarkan data **validasi**.
3. **optimize**: strategi **pulse-and-glide** (GAS sampai `v_high`, LEPAS sampai `v_low`) yang memenuhi batas waktu dan batas kendaraan.
4. **serve**: API saran untuk dashboard (`server.js`). Kontrak di [docs/INTEGRATION.md](docs/INTEGRATION.md).

> **Hanya saran ke driver.** Tidak ada perintah ke VESC, CAN atau UART.
> Angka strategi adalah **PREDIKSI model** dan belum diverifikasi di kendaraan. Rencana pembuktian ada di [docs/VALIDATION.md](docs/VALIDATION.md).
> Aturan lomba di `config/competition_rules.yaml` masih kosong (`verified: false`), sehingga batas waktu memakai **asumsi** `track.yaml`.

## 1. Instalasi

**Windows PowerShell**

```powershell
cd Telemetry_Urban\Machine_Learning
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1          # jika diblokir: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Linux / macOS**

```bash
cd Telemetry_Urban/Machine_Learning
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 2. Perintah

| Perintah | Isi |
|---|---|
| `python main.py demo` | Demo lengkap dengan **6 run SINTETIS** (±30 s) → `demo_output/`. Tanpa mobil dan tanpa broker |
| `python main.py ingest` | Membaca `data/raw/*.csv` → `data/processed/`, `reports/ingest_report.csv` |
| `python main.py train` | Model fisika + ML → `models/artifacts/`, `reports/metrics_*.json` |
| `python main.py optimize` | Strategi → `reports/strategy.json` (exit code 2 bila status bukan OK) |
| `python main.py all` | ingest + train + optimize (±3–4 menit di CPU untuk 40 log) |
| `python main.py serve` | API di `http://127.0.0.1:8001` |

Opsi umum:
- `--raw-dir <folder>`: folder log mentah.
- `--output-root <folder>`: semua keluaran (processed, artifacts, reports) ditulis ke folder terpisah, sehingga hasil resmi tidak tertimpa.

```powershell
python main.py all --raw-dir D:\log_vesc --output-root D:\hasil_coba
python main.py serve --output-root D:\hasil_coba --port 8011
```

Pengujian:

```powershell
python -m pytest -q tests                              # unit + regresi (data sintetis & fixture)
node --test integration/strategy_client.test.js        # logika indikator di sisi dashboard
```

## 3. Menambah log baru

1. Salin CSV VESC (pemisah `;`) ke `data/raw/`, atau ke folder sendiri lalu pakai `--raw-dir`. **Jangan** buka lalu save ulang file di Excel, karena angkanya bisa rusak (ditolak sebagai `NON_NUMERIC`).
2. Jalankan `python main.py all --output-root <folder baru>`.
3. Buka `<folder>/reports/ingest_report.csv` dan `ingest_reason_counts.json` untuk melihat file yang ditolak beserta alasannya.
4. Jika hasilnya bagus, jalankan ulang tanpa `--output-root` untuk memperbarui hasil resmi.

CSV mentah, `.joblib` dan `data/processed/` **tidak** masuk Git (lihat `.gitignore`).

## 4. Cara membaca laporan

### `reports/ingest_report.csv` (satu baris per file)

| Kolom | Arti |
|---|---|
| `status` | `ok`, `rejected` atau `duplicate`. `reason_codes`: `SCHEMA`, `NON_NUMERIC`, `NO_TIME`, `NO_ENERGY`, `ENERGY_INCONSISTENT`, `GPS_INSUFFICIENT`, `NOT_MOVING`, `DUPLICATE`, `OVERLAP` |
| `n_sessions`, `n_midnight_rollovers`, `n_clock_resets` | Waktu GPS (ms-of-day) yang melewati tengah malam disambung; reset jam memulai sesi baru |
| `n_vesc_gaps`, `vesc_gap_s` | Celah log VESC > 1 s. Interval ini **tidak** dihitung untuk energi maupun jarak |
| `fix_reject_counts` | Fix GPS yang ditolak: `no_fix_postime`, `coords`, `speed_out_of_range`, `hacc`, `latency`, `order`, `frozen`, `spike`, `short_segment` |
| `coverage` | Fraksi waktu yang punya data VESC dan GPS valid sekaligus |
| `wh_out_valid`, `wh_regen_valid` | Energi keluar dan regen pada interval valid |
| `wh_comparable`, `distance_m` | Energi bersih dan jarak pada **interval yang sama** |
| `wh_per_km`, `km_per_kwh` | Konsumsi. Kosong (`null`) bila jarak 0, tidak pernah NaN di JSON |
| `fit_ok` / `comparable` | Layak dipakai fit model / layak dibandingkan antar sesi. Alasannya ada di `comparable_reasons` |

### `reports/strategy.json` (schema 2)

- `status`:
  - `OK`
  - `INFEASIBLE`: tidak ada kandidat yang memenuhi batas; `best = null`.
  - `BLOCKED`: hanya ada parameter gabungan dan `allow_pooled_fallback: false`.
  - `CONFIG_ERROR`: konfigurasi tidak valid.
- `best`: nilai **yang ditampilkan ke driver** (sudah dibulatkan 0.1 km/h dan 0.1 A, lalu disimulasikan ulang).
- `constraints`: status tiap batas.
  - `ok` / `violated`.
  - `not_configured`: batas belum diisi.
  - `not_evaluated`: simulator tidak memodelkannya, misalnya arus motor.
- `internal_optimum`: hasil GA sebelum pembulatan. `rounding`: alasan nilai tampilan bisa berbeda dari pembulatan terdekat.
- `status_detail`: fisika layak / batas lomba terpenuhi / aturan terverifikasi / kendaraan tervalidasi. Keempatnya **terpisah**.
- `sensitivity`: perubahan Wh/km dan margin waktu bila dt, daya, hambatan, α, delay driver, syarat kecepatan atau jarak diubah.
- `baseline_constant_speed`: pembanding **SIMULASI**. Model daya burn (α·F·v + β) dikalibrasi dari fase burn, sehingga angka kecepatan konstan adalah ekstrapolasi.
- `best_real_run_same_config`: run **AKTUAL** terbaik dengan konfigurasi yang sama. Ini bukan uji A/B, dan run tersebut ikut dipakai training.
- `strategy_last_valid.json`: strategi OK terakhir. Hanya untuk arsip; API **tidak** memakainya bila strategi terbaru gagal.

### `reports/metrics_*.json`, `energy_val_runs.csv`, `energy_test_runs.csv`

- Model dipilih berdasarkan **validasi**:
  - `battery_power`: MAE Wh/km per run.
  - `motor_current`: MAE ternormalisasi.
- Angka test dihitung **setelah** pemilihan model.
- Ambang anomali arus = kuantil 99.5% |residual| di validasi.

## 5. Satuan dan asumsi

| Besaran | Satuan | Catatan |
|---|---|---|
| Kecepatan internal | m/s | Hanya dari GPS (`gnss_gVel`). Kecepatan VESC/roda tidak dipakai (rasio erpm/v berubah 188–7665 antar sesi) |
| `gnss_posTime` | ms sejak tengah malam (UTC) | −1 = tidak ada fix |
| Daya, energi | W, Wh | Baterai: `input_voltage × current_in` |
| α (`alpha`) | kg (= M/η) | Tanpa massa aktual, efisiensi tidak bisa dipisahkan |
| β (`beta`) | W | Rugi tetap saat burn |
| c0, c2 | m/s², 1/m | Perlambatan coast = c0 + c2·v² |

Asumsi yang harus diganti dengan data resmi (`config/track.yaml`, `config/competition_rules.yaml`):
- Panjang lap 1000 m × 10 lap.
- Rata-rata minimum 6.5 m/s.
- Latency GPS, reaksi driver dan margin waktu = 0 ("BELUM DIUKUR").
- Tegangan nominal 58.5 V.
- Batas arus baterai/motor belum diisi.

## 6. Hasil saat ini (data aktual s/d 26 Juli 2026, 40 file)

- **Ingest:**
  - 29 file layak fit, 28 layak dibandingkan.
  - Ditolak: 1 `GPS_INSUFFICIENT`, 1 `SCHEMA`, 4 `NON_NUMERIC`, 1 `NO_ENERGY`, 4 `DUPLICATE`.
- **Fisika:**
  - Hambatan coast di Pocan: c0 = 0.053 m/s², c2 = 0.00042 /m.
  - Burn `ratio_3300`: α = 159 kg, β = 69 W (45 segmen, 4 run, data paling sedikit).
  - Ketidakpastian bootstrap ada di `reports/physics_fit.json`.
- **Pemilihan model `battery_power`:**
  - Terpilih `physics_ctx` (fisika + konteks lintasan/drivetrain), berdasarkan MAE Wh/km per run di validasi.
  - MAE daya per baris di test: 49 W (HGB 55 W).
- **Strategi** (Pocan, `ratio_3300`, asumsi 6.5 m/s), **SIMULASI**:
  - GAS di ≤ 19.8 km/h sampai 27.4 km/h, arus ~11.3 A.
  - Konsumsi 3.61 Wh/km, margin waktu 6.5 s.
  - Pembanding **AKTUAL**: run terbaik dengan konfigurasi sama 3.88 Wh/km (rata-rata 3 run: 4.01 ± 0.18).
- **Sensitivitas:**
  - Hambatan ±20% → 2.91–4.37 Wh/km.
  - Delay driver 1 s → 3.74 Wh/km.
  - Syarat 6.75 m/s → ambang ini melanggar batas waktu.

## 7. Keterbatasan

- Lintasan dianggap datar. Tidak ada model pengereman di tikungan, tanjakan, angin, sag tegangan, atau konsumsi aksesori.
- Burn dimodelkan sebagai daya konstan. Arus motor dan torsi tidak dimodelkan (`motor_current: not_evaluated`).
- Daya burn dibatasi ke rentang yang pernah teramati di drivetrain tersebut (tanpa ekstrapolasi).
- Energi dan jarak berasal dari sensor VESC dan GPS di mobil. **Belum ada pengukuran independen.**
- `.joblib` terikat versi scikit-learn. Jika versinya berganti, jalankan ulang `python main.py train`.

## 8. Troubleshooting

| Gejala | Penyebab / solusi |
|---|---|
| `pytest` crash `NodeId._str_cache` | Gunakan pytest < 9.2 (sudah di `requirements.txt`) |
| `optimize` exit code 2 | Lihat `status` dan `infeasible.reason` di `strategy.json`. Biasanya batas waktu terlalu ketat, bounds tidak cocok dengan data, atau parameter lintasan/drivetrain tidak ada |
| API selalu `UNAVAILABLE` | Baca `recommendation.reasons`. Di mode live, wajib ada `gps_valid` dan `timestamp_ms` yang segar (< 2 s) |
| `/health` → `limited` | Model atau strategi tidak ada atau tidak cocok. Lihat `limited_reasons` |
| Strategi demo ditolak live | Memang disengaja (`SYNTHETIC_STRATEGY_NOT_FOR_LIVE`) |
| Banyak file `NON_NUMERIC` | CSV di-save ulang lewat Excel. Ambil file asli dari SD card |

## 9. Struktur

| Folder | Isi |
|---|---|
| `src/data/` | `ingest.py` (timebase, validasi GPS, energi, laporan), `split.py` (split per run + coverage) |
| `src/models/` | `physics.py`, `registry.py` (linear / HGB / MLP) |
| `src/training/` | `pipeline.py` (train, seleksi di validasi, provenance) |
| `src/optimization/` | `race.py` (spesifikasi lomba), `simulator.py` (RK4 + coast analitik), `strategy.py` (GA + grid, pembulatan, sensitivitas) |
| `src/inference/` | `predictor.py` (kontrak v2), `server.py` (Flask) |
| `src/synthetic.py`, `src/demo.py` | Generator run sintetis (berlabel) dan demo |
| `integration/` | Klien referensi JS beserta tesnya, serta pemeriksa `server.js` dan `Mobile.html` |
| `docs/` | `INTEGRATION.md`, `VALIDATION.md`, `REVISI_2026-12.md`, audit lama |
| `legacy/` | Kode dan README lama. Tidak dipakai, hanya untuk referensi |

## 10. Roadmap

1. **Data dari tim:** rulebook, massa mobil+driver, nama gear untuk `ratio_*`, satuan GPS di firmware, latency GPS dan waktu reaksi driver.
2. **Uji A/B** sesuai `docs/VALIDATION.md` dengan alat ukur energi independen.
3. **Sensor fusion** GPS + IMU + kecepatan roda (setelah rasio roda tetap), untuk kecepatan yang lebih rapat dari 1 Hz.
4. **Peta efisiensi motor** (arus/torsi vs rpm), untuk menggantikan model daya konstan dan mengevaluasi batas arus motor.
5. **Kemiringan lintasan** dari IMU atau altitude GPS, lalu segmentasi lintasan (tikungan, tanjakan).
6. **Sag tegangan baterai** dan konsumsi aksesori dalam neraca energi.
7. **MPC / strategi per segmen**: ambang berbeda per bagian lintasan, setelah model segmen tersedia.
