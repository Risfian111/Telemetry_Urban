# Rencana Validasi Strategi di Kendaraan (uji A/B)

Untuk: tim Electrical & Propulsion dan driver Nogogeni Urban.

Status saat ini: strategi di `reports/strategy.json` adalah **PREDIKSI model fisika**.
`status_detail.vehicle_validated = false`. Ubah status itu hanya setelah uji di bawah ini selesai dan hasilnya dicatat.

## 1. Pertanyaan yang dijawab

1. **Apakah data cukup valid untuk membandingkan dua sesi?**
   Ya, jika kedua run berstatus `comparable = true` di `reports/ingest_report.csv`. Syaratnya:
   - coverage interval VESC+GPS ≥ 90%
   - jarak ≥ 1 km
   - fix GPS yang ditolak ≤ 5%
   - energi konsisten
2. **Apakah strategi selesai dalam batas waktu dan batas kendaraan?**
   - Di simulasi: lihat `best.constraints` dan `finish_margin_s`.
   - Di kendaraan: catat waktu tempuh resmi dan arus puncak (log VESC).
3. **Berapa konsumsi dan ketidakpastiannya?**
   Wh/km per run diukur dari interval yang sama dengan jarak (`wh_comparable / distance`).
   Ketidakpastian dari variasi antar-run ditunjukkan di §3.

## 2. Bukti yang sudah ada dan belum ada

| Bukti | Status |
|---|---|
| Energi dari penghitung VESC vs ∫V·I dt | Selisih median 0.4%, maks 0.7% (29 run). **Kedua sumber berasal dari sensor VESC yang sama, jadi ini bukan pengukuran independen** |
| Energi dari alat independen (wattmeter / shunt eksternal / kWh charger) | **BELUM ADA** |
| Jarak dari GPS vs panjang lap resmi | **BELUM** (panjang lap di `track.yaml` masih asumsi 1000 m) |
| Strategi diuji di kendaraan | **BELUM** |

Dengan kondisi ini, angka Wh/km hanya valid untuk **membandingkan** run yang diukur dengan alat yang sama. Angka absolutnya belum terverifikasi.

## 3. Variasi antar-run dari data asli (dasar jumlah ulangan)

Run `comparable` per konfigurasi, data s/d 26 Juli 2026 (**data aktual**):

| Lintasan | Drivetrain | n | Wh/km rata-rata | SD | CV |
|---|---|---|---|---|---|
| Pocan | ratio_1070 | 8 | 4.77 | 0.23 | 4.8% |
| Pocan | ratio_700 | 7 | 4.90 | 0.38 | 7.7% |
| Pocan | ratio_3300 | 3 | 4.01 | 0.18 | 4.4% |
| PPNS | ratio_700 | 5 | 7.53 | 1.11 | 14.7% |

Variasi ini mencakup run dari hari, driver, dan cuaca yang berbeda. Variasi dalam satu hari biasanya lebih kecil, tetapi belum diukur.

Dengan CV ≈ 5%, uji dua sisi α = 0.05, power 80%, kebutuhan run kira-kira:

| Selisih yang ingin dibuktikan | Run per strategi (tidak berpasangan) |
|---|---|
| 10% | ~5 |
| 5% | ~16 |
| 3% | ~44 |

Prediksi model saat ini: strategi 3.61 Wh/km (**simulasi**), dibanding run terbaik `ratio_3300` di Pocan 3.88 Wh/km (**aktual**, run training).
Selisihnya ~7%. Artinya dibutuhkan **minimal ~8–10 run per strategi**, kecuali variasi dalam satu hari terbukti jauh lebih kecil.

## 4. Desain uji

- **A** = cara mengemudi biasa (baseline). **B** = strategi GAS/LEPAS dari `strategy.json` (ambang `best.v_low_kmh`, `best.v_high_kmh`, `best.burn_current_a`).
- Lintasan, drivetrain, ban, tekanan ban dan driver dibuat sama. Pakai baterai dengan SOC awal yang mirip; catat tegangan awal.
- Urutan **ABBA / BAAB** berselang-seling dalam satu sesi, supaya tren suhu, angin dan baterai tidak berat sebelah ke satu strategi.
- Kecepatan rata-rata A dan B harus sama dengan syarat lomba (±2%). Bandingkan Wh/km hanya pada kecepatan rata-rata yang setara: konsumsi sangat bergantung pada kecepatan (`strategy.json → sensitivity_min_avg_speed`).
- Setiap run: log VESC SD utuh, rekaman CSV `Mobile.html` (IMU), waktu start/finish manual, catatan cuaca/angin, dan catatan kejadian (lalu lintas, berhenti).
- Pakai alat ukur energi independen bila ada (wattmeter DC/shunt di jalur baterai). Catat Wh-nya di logbook.

## 5. Analisis

```powershell
# taruh log uji di folder baru, jangan campur dengan data training
python main.py ingest --raw-dir D:\uji_ab_2027-01 --output-root D:\hasil_uji_ab
```

1. Buang run dengan `comparable = false`. Laporkan alasannya (`comparable_reasons`), jangan diam-diam.
2. Wh/km per run diambil dari `wh_per_km` (interval VESC dan GPS yang sama).
3. Bandingkan B vs A dengan selisih rata-rata, interval kepercayaan 95% (t-test atau bootstrap per run), dan n per kelompok.
4. Bandingkan juga prediksi model: `pred_wh_per_km` vs B terukur. Jika errornya > 10%, model fisika perlu di-fit ulang dengan data baru sebelum strategi dipakai lomba.
5. Cek apakah driver benar-benar mengikuti ambang: lihat jejak kecepatan dan arus (berapa kecepatan saat GAS/LEPAS sebenarnya).

## 6. Kriteria lolos

- Semua run B selesai dalam batas waktu dengan margin ≥ waktu reaksi yang diukur.
- Arus puncak B ≤ batas baterai/motor (isi `vehicle.max_*_current_a` di `track.yaml`).
- Interval kepercayaan selisih (B − A) seluruhnya < 0. Jika interval memotong 0, hasilnya **tidak terbukti**, bukan "lebih hemat".

Setelah lolos, catat ringkasannya di logbook tim, lalu ubah `status.verified` di `track.yaml` dan `competition_rules.yaml` hanya untuk bagian yang memang sudah diverifikasi.
