# Integrasi Dashboard ↔ API Strategi (kontrak v2)

Untuk: tim Electrical & Propulsion yang mengelola `server.js`, `Mobile.html` dan firmware ESP.

> **Sistem ini hanya memberi SARAN ke driver.** Tidak ada perintah throttle, duty, arus, CAN/UART atau VESC yang dikirim.
> Jika data tidak valid, yang ditampilkan adalah "—" beserta alasannya. Tidak pernah GAS.

## 1. Jalur data

```
ESP (GPS + VESC) ──MQTT──▶ server.js ──POST /predict──▶ API Python (main.py serve, port 8001)
                                  ◀── recommendation ──┘
                  server.js ──socket.io 'aiStrategy'──▶ dashboard (laptop)

ESP ──MQTT (JSON vesc/data)──▶ Mobile.html (HP)    ← TIDAK memakai API; ambang manual + logika lokal yang sama
```

| Komponen | Sumber kecepatan | Logika keputusan |
|---|---|---|
| `server.js` | topik `gps/speed` (atau baris InfluxDB `gps_speed`) | API v2 (histeresis per `session_id` di server Python) |
| `Mobile.html` | field `speed` di JSON `vesc/data` (dianggap **knot**, ×1.852) | `stratDecide()` lokal, salinan `integration/strategy_client.js → localDecide()` |

Logika referensi ada di `integration/strategy_client.js` dan diuji dengan `node --test integration/strategy_client.test.js`.
Kalau logika di `server.js` atau `Mobile.html` diubah, ubah juga file referensi ini dan jalankan ulang tesnya.

## 2. Satuan (WAJIB dikonfirmasi tim firmware)

| Tempat | Asumsi saat ini | Status |
|---|---|---|
| `server.js`: topik MQTT `gps/speed` | `kmh` (env `GPS_SPEED_UNIT`, nilai `mps`, `kmh` atau `knot`) | **BELUM DIKONFIRMASI** |
| `Mobile.html`: JSON `speed` | knot (×1.852 → km/h) | **BELUM DIKONFIRMASI** |
| Log VESC SD `gnss_gVel` | m/s | Dicek dari data: konsisten dengan jarak/waktu GPS |

Kedua asumsi di atas bertentangan bila firmware yang sama mengirim kedua aliran. Cara memeriksanya: jalankan mobil pada kecepatan konstan yang diketahui (mis. dibandingkan dengan GPS HP), lalu catat nilai mentah `gps/speed` dan `speed`.

API **tidak menebak satuan**. Field `speed` tanpa `speed_unit` ditolak dengan HTTP 400.

## 3. Request `POST /predict`

```json
{
  "speed": 23.1, "speed_unit": "kmh", "speed_source": "gps",
  "gps_valid": true, "gps_sats": 8,
  "timestamp_ms": 1797000000000,
  "session_id": "srv-m1abc-x7k2p0", "vehicle_id": "nogogeni-urban",
  "mode": "live",
  "current_in": 8.2
}
```

| Field | Wajib | Keterangan |
|---|---|---|
| `gps_speed_mps` **atau** `speed` + `speed_unit` + `speed_source` | ya (untuk saran) | `gps_speed_mps` adalah bentuk kanonik. `speed_source` selain `gps` diterima, tetapi tidak dipakai untuk saran (`NON_GPS_SPEED_REJECTED`) |
| `gps_valid` | ya | Tanpa field ini → `GPS_VALIDITY_UNKNOWN` (tidak ada saran) |
| `gps_sats` | dianjurkan | < 4 → `GPS_LOW_SATS` |
| `timestamp_ms` | ya di `live` | Waktu **sampel diterima**, bukan waktu polling. Umur > 2 s → `STALE_DATA`; lebih dari 0.5 s di masa depan → `FUTURE_TIMESTAMP` |
| `session_id` | dianjurkan | Kunci state histeresis. Buat yang baru tiap start, (re)connect MQTT dan reset sesi |
| `previous_action` | opsional | Untuk klien yang menyimpan state sendiri tanpa `session_id` (`BURN`/`COAST`) |
| `mode` | opsional | `live` (default), `replay` atau `demo`. Strategi sintetis ditolak di `live` |
| `duty_cycle`, `input_voltage`, `erpm`, `current_in`, `current_motor` | opsional | Untuk prediksi arus dan anomali. Terpisah dari saran |

Pelanggaran skema (tipe salah, NaN, satuan tidak dikenal, kecepatan saling bertentangan, kecepatan > 60 m/s) → **HTTP 400** `{"success": false, "error": "..."}`.

## 4. Response

```json
{"success": true, "prediction": {
  "contract_version": "2",
  "recommendation": {
    "status": "OK", "action": "HOLD", "effective_action": "BURN", "hold_action": "BURN",
    "v_low_kmh": 19.8, "v_high_kmh": 27.4, "burn_current_a": 11.3, "burn_power_w": 661.05,
    "strategy_id": "…", "synthetic": false, "reasons": [], "messages": []
  },
  "current":  {"status": "UNAVAILABLE", "reasons": ["…"]},
  "anomaly":  {"status": "NOT_EVALUABLE", "detected": null}
}}
```

Klien **hanya** boleh menampilkan GAS/LEPAS bila `recommendation.status == "OK"` **dan** `effective_action` bernilai `BURN` atau `COAST`.
Selain kondisi itu, tampilkan "—" dan `messages` (bahasa Indonesia).

| `reasons` | Arti | Tindakan |
|---|---|---|
| `HYSTERESIS_NOT_INITIALIZED` | Kecepatan di dalam pita dan belum ada aksi sebelumnya | Normal saat start. Saran muncul setelah kecepatan melewati salah satu ambang |
| `STALE_DATA`, `TIMESTAMP_MISSING`, `FUTURE_TIMESTAMP` | Masalah waktu sampel | Periksa koneksi MQTT dan jam laptop |
| `GPS_INVALID`, `GPS_LOW_SATS`, `GPS_VALIDITY_UNKNOWN`, `NO_GPS_SPEED` | GPS belum layak | Tunggu fix |
| `STRATEGY_*`, `PHYSICS_ARTIFACT_MISSING` | File strategi tidak ada, tidak cocok atau tidak layak | Jalankan `python main.py optimize` |
| `SYNTHETIC_STRATEGY_NOT_FOR_LIVE` | Strategi berasal dari demo sintetis | Jangan dipakai di mobil |

Status lain: `GET /health` (mode terbatas bila model atau strategi tidak ada), `GET /model-info`, dan `POST /predict/batch` (maksimal 5000 sampel, diproses berurutan).

## 5. Transisi indikator

```
             v ≤ v_low                    v ≥ v_high
  "—" ───────────────────▶ GAS ◀───────────────────▶ LEPAS
   ▲        (di dalam pita: aksi terakhir dipertahankan)
   │
   └── GPS invalid / satelit < 4 / data > 2 s / MQTT putus / ambang diubah / API error
       → state DIHAPUS. Setelah pulih, saran baru muncul setelah melewati ambang lagi.
```

Saat start atau setelah data tidak valid, **tidak ada default LEPAS**. Versi lama memakai default ini, sehingga driver bisa mendapat saran tanpa dasar.

## 6. Migrasi dari v1

| v1 | v2 |
|---|---|
| `{"gps_speed_mps": v}` saja | Tetap diterima, tetapi tanpa `gps_valid` atau `timestamp_ms` (mode live) hasilnya UNAVAILABLE |
| `rec.action == "HOLD"` → klien memakai `lastAction` atau default `COAST` | Gunakan `effective_action`. Klien tidak menyimpan default |
| Rekomendasi selalu ada bila `strategy.json` ada | `status` OK atau UNAVAILABLE beserta `reasons` |
| Ambang anomali = 3 × MAE test | Kuantil 99.5% residual validasi. `anomaly.status` bernilai `EVALUATED` atau `NOT_EVALUABLE` |
| Error skema → 500 / hasil aneh | HTTP 400 dengan pesan |

## 7. Pengujian integrasi (tanpa mobil, tanpa broker)

```powershell
cd Machine_Learning
node --test integration/strategy_client.test.js                       # logika referensi
node integration/check_server_ai_block.js "..\..\NOGOGENI 2026\Telemetry Electric\server.js"   # blok AI server.js (mock)
# opsional, dengan API lokal:  python main.py serve --port 8011  lalu tambahkan argumen  http://127.0.0.1:8011/predict
python integration/check_mobile_strategy.py "<path>\Mobile.html" --screenshot phone.png   # Chrome/Edge headless, MQTT di-stub
```

`server.js` dan `Mobile.html` berada di folder `Telemetry Electric` (di luar repo ini). Path di atas perlu disesuaikan dengan lokasinya di komputer masing-masing.
