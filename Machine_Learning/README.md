# ML Telemetri & Strategi — Nogogeni Electric

Pipeline untuk log VESC mobil listrik Nogogeni:

1. Membersihkan log mentah.
2. Memodelkan konsumsi energi dari data asli.
3. Mencari strategi **pulse-and-glide** (gas, lalu meluncur) paling hemat.
4. Menyajikan rekomendasi live ke dashboard (`server.js`).

> Semua angka strategi di sini adalah **prediksi model**. Penghematan nyata harus dibuktikan dengan uji jalan.
> Parameter lomba (kecepatan rata-rata minimum, panjang lap) masih **ASUMSI** sampai diisi dari rulebook.

## Cara pakai

```bash
cd Machine_Learning
.venv\Scripts\activate            # atau: python -m venv .venv && pip install -r requirements.txt
python main.py all                # ingest + train + optimize (~3 menit, CPU)
python main.py serve              # server di http://127.0.0.1:8001 (dipanggil server.js)
python -m pytest -q tests         # 32 test
```

Perintah terpisah: `ingest`, `train`, `optimize`, `serve`.

Log VESC baru cukup ditaruh di `data/raw/` (CSV VESC, pemisah `;`), lalu jalankan `python main.py all`.

## Alur

```
data/raw/*.csv ──ingest──▶ data/processed/telemetry_clean.csv + split.json
                          reports/ingest_report.csv  (status & Wh/km per file)
        ──train──▶ models/artifacts/physics.json            (model fisika)
                   models/artifacts/<task>/model.joblib + metadata.json
                   reports/metrics_*.json, energy_test_runs.csv, figures/
        ──optimize──▶ reports/strategy.json, figures/strategy.png
        ──serve──▶ POST /predict  →  server.js → event socket 'aiStrategy'
```

| Folder | Isi |
|---|---|
| `src/data/` | Ingest, quality gate, deteksi lintasan, split per run |
| `src/models/` | `physics.py` (model fisika), `registry.py` (linear / HGB / MLP) |
| `src/training/` | Training, evaluasi, dan simpan artefak |
| `src/optimization/` | Simulator + GA pulse-and-glide |
| `src/inference/` | Predictor + server Flask |
| `config/` | `settings.yaml`, `track.yaml` (ASUMSI lomba), `competition_rules.yaml` (TODO) |
| `legacy/` | Kode lama (skema F1, ×500, scaler salah). Tidak dipakai, disimpan untuk referensi |
| `docs/AUDIT_2026-08-12.md` | Audit yang menjadi dasar refactor ini |

## Keputusan penting & alasannya (dari inspeksi data asli)

**Kecepatan diambil dari GPS (`gnss_gVel`), bukan dari `speed_meters_per_sec` VESC.**
Rasio erpm/speed VESC berubah 188–7665 antar file karena setting roda/gear di VESC berbeda tiap sesi. Kecepatan 30 m/s (108 km/h) yang ada di dataset lama itu salah. Kecepatan GPS selalu ~6–7 m/s.

**Quality gate per file:**

| Kasus | Jumlah file | Cara dideteksi / ditangani |
|---|---|---|
| Di-save ulang lewat Excel (angka jadi `703.000.021`, Wh ×10) | 4 | Cek sel non-numerik + ΔWh VESC vs ∫V·I dt |
| Duplikat isi (beda nama) | 4 | Dibuang lewat hash MD5. Tanpa ini, run yang sama bisa masuk train *dan* test |
| Skema lain (`295 gbt`, hasil olahan Excel) | 1 | Ditolak (kolom wajib tidak ada) |
| Tanpa energi | 1 | Ditolak |

Dari 40 file (termasuk 4 log 26 Juli 2026), **29 run valid**. Satu log Juli ditolak karena GPS valid hanya 10%.

**Split per run**, distratifikasi per lintasan (Pocan / PPNS / GBT, terdeteksi otomatis dari GPS). Tidak ada split per baris.

**Dua model terpisah:**

- **`battery_power`**: daya baterai dari (kecepatan, akselerasi). Input inilah yang bisa direncanakan strategi.
- **`motor_current`**: arus dari (duty, tegangan, erpm). Dipakai untuk residual monitoring bila input lengkap tersedia.

**Model fisika**, dengan parameter yang di-fit dari data lomba:

- Segmen **coast** (arus ≈ 0) berfungsi sebagai uji coast-down: `dv/dt = −(c0 + c2·v²)`.
- Segmen **burn** di-fit lewat neraca energi per segmen: `∫P dt = α·[Δ½v² + ∫(c0+c2v²)v dt] + β·T`.
- Fit per baris tidak dipakai: akselerasi dari GPS 1 Hz terlalu bising sehingga slope-nya bias ke nol (sempat menghasilkan M/η = 43 kg, mustahil).
- Coast di-fit per **lintasan**; burn (α, β) di-fit per **drivetrain**.
- Drivetrain dikenali dari rasio erpm / kecepatan GPS saat burn (`drivetrains` di `settings.yaml`).

## Hasil (data s/d 26 Juli 2026, seed 42)

**Temuan utama: konfigurasi drivetrain menentukan efisiensi.**

| Drivetrain (rasio erpm/v) | Kapan dipakai | α = M/η | β (rugi tetap saat burn) | Wh/km terukur di Pocan |
|---|---|---|---|---|
| `ratio_3300` | GBT 2025, Pocan Juli 2026 | 177 kg | **11 W** | **3.88–4.21** |
| `ratio_1070` | Maret 2026 | 123 kg | 191 W | 4.63–6.24 |
| `ratio_700` | April 2026 | 142 kg | 139 W | 4.31–5.35 |

- Dengan `ratio_3300`, hampir tidak ada rugi tetap. Kemungkinan motor berputar lebih cepat dengan arus lebih kecil, sehingga rugi I²R turun.
- **Jangan kembali ke rasio rendah tanpa alasan kuat.**
- Catatan: α/β `ratio_3300` berasal dari 43 segmen burn saja, jadi ketidakpastiannya lebih besar dari dua drivetrain lain.

**Hambatan coast per lintasan**, sebagai perlambatan saat meluncur di 7 m/s:

| Lintasan | Perlambatan di 7 m/s | Keterangan |
|---|---|---|
| Pocan | 0.074 m/s² | Crr ≈ 0.0055 |
| GBT | 0.076 m/s² | |
| PPNS | 0.160 m/s² | Tikungan rapat. Wh/km di PPNS 7–9.6, tidak bisa dibandingkan langsung dengan Pocan |

**Prediksi energi run TEST hanya dari jejak kecepatan GPS** (`reports/energy_test_runs.csv`):

| Model | Error |
|---|---|
| HGB | +3.6% s/d +32% |
| Fisika | +3.0% s/d +47% |

Run yang meleset besar (`running_4_pocan_15_maret`): 20% waktu coasting menunjukkan akselerasi > 0.1 m/s² padahal motor mati. Penyebabnya bisa turunan atau noise GPS, dan tanpa data kemiringan/IMU tidak ada model yang bisa membedakannya.

**Model arus (`motor_current`, HGB):**

| Target | MAE | R² |
|---|---|---|
| current_in | ~0.8 A | ~0.65 |
| current_motor | ~1.6 A | ~0.65 |

Angkanya terbatas karena untuk duty/erpm yang sama, arus asli bervariasi 4.5–12 A antar run (kemungkinan VESC dalam mode kontrol arus).

**Strategi optimum** (Pocan, `ratio_3300`, syarat rata-rata 6.5 m/s = 23.4 km/h, ASUMSI):

> **Gas ~11 A (≈660 W) saat turun ke 20.7 km/h, lepas di 26.2 km/h.** Burn ~3 s, coast ~21 s.
>
> | Pembanding | Wh/km |
> |---|---|
> | Prediksi strategi optimum | **3.70** |
> | Run nyata terbaik di konfigurasi yang sama (26 Juli) | 3.88 (terukur) |
> | Kecepatan konstan | 4.08 (prediksi) |
>
> Prediksi penghematan hanya **~5%**: tim di Juli sudah mendekati optimum.
> GA dicek silang dengan grid search (GA ≤ grid). Kurva Wh/km vs syarat kecepatan ada di `strategy.json` → `sensitivity_min_avg_speed`.

**Dashboard `Mobile.html`** (folder induk) sekarang punya bar **STRATEGI**:

- Indikator besar **GAS / LEPAS** dari kecepatan GPS (fallback EKF).
- Pakai histeresis di antara dua ambang.
- Ambang bisa diedit dan tersimpan di browser.
- Jalan langsung di HP, tidak butuh server Python.
- Setelah menjalankan `python main.py optimize` lagi, salin `v_low_kmh` / `v_high_kmh` dari `reports/strategy.json` ke kolom GAS ≤ / LEPAS ≥.

## API (`python main.py serve`, port 8001)

`POST /predict`, contoh body:

```json
{"gps_speed_mps": 6.1, "current_in": 8.2, "duty_cycle": 0.6, "input_voltage": 58.5, "erpm": 4200}
```

- Cukup kirim `gps_speed_mps` untuk mendapat **rekomendasi** `BURN` / `COAST` / `HOLD`.
- Kalau `duty_cycle`, `input_voltage`, dan `erpm` ikut dikirim, server juga memprediksi arus.
- Kalau arus terukur ikut dikirim, server juga menghitung residual + flag anomali (ambang = 3 × MAE test).
- `input_validity_score` = fraksi fitur dalam rentang data latih. **Ini bukan confidence model.**
- `degraded: true` artinya ada input di luar rentang latih.

Endpoint lain: `GET /health`, `GET /model-info`, `POST /predict/batch`.

`server.js` (folder induk) sudah disesuaikan:

- Mengirim kecepatan GPS (perlu ≥4 satelit), bukan speed VESC.
- Tidak lagi mengarang duty dari `pzem.current/100`.
- Event `aiStrategy` sekarang berisi `action`, `message`, `v_low_kmh`, `v_high_kmh`, `target_burn_current_a`, dan `current_anomaly`.
- **Asumsi:** `gps/speed` (topik MQTT lama) dalam km/h. Firmware JSON baru yang dibaca `Mobile.html` mengirim `speed` dalam **knot**. Cek firmware mana yang dipakai `server.js`, lalu sesuaikan `GPS_SPEED_UNIT` di `server.js`.

## Yang masih dibutuhkan dari tim

1. **Rulebook**: isi `config/competition_rules.yaml` dan `config/track.yaml` (kecepatan rata-rata minimum / batas waktu, panjang lap, jumlah lap), lalu ubah `verified: true`.
2. **Massa mobil + driver**, supaya efisiensi drivetrain η = M/α bisa dihitung.
3. **Konfigurasi motor/gear yang sebenarnya** untuk tiap `ratio_*`, supaya bisa diberi nama yang benar dan dicatat di logbook.
4. **Data IMU/kemiringan.** Firmware baru mengirim IMU via MQTT, tapi kolom IMU di log VESC (SD) masih 0 semua. Kalau CSV dari tombol REC CSV di `Mobile.html` disimpan, data itu bisa dipakai untuk memodelkan tanjakan.
5. **Uji jalan** strategi di Pocan dengan `ratio_3300`. Bandingkan Wh/km terukur vs 3.88 (run terbaik saat ini).

## Keterbatasan

- Simulator menganggap lintasan datar, tanpa pengereman di tikungan, dan start dari diam sekali.
- Daya burn dibatasi ke rentang yang pernah teramati (p5–p95 data latih, ~200–600 W). Optimizer tidak mengekstrapolasi.
- Model `.joblib` terikat versi scikit-learn. Jika versinya diganti, jalankan ulang `python main.py train`.
