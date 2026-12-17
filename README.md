# Telemetry Urban — Nogogeni ITS (Electric)

Analisis telemetri VESC dan **saran strategi pulse-and-glide untuk driver** mobil listrik Nogogeni Urban.

- Isi utama: [`Machine_Learning/`](Machine_Learning/README.md). Berisi pipeline ingest → model → strategi → API.
- Integrasi dashboard (`server.js`, `Mobile.html`): [`Machine_Learning/docs/INTEGRATION.md`](Machine_Learning/docs/INTEGRATION.md).
- Rencana uji di kendaraan: [`Machine_Learning/docs/VALIDATION.md`](Machine_Learning/docs/VALIDATION.md).
- Catatan revisi terakhir: [`Machine_Learning/docs/REVISI_2026-12.md`](Machine_Learning/docs/REVISI_2026-12.md).

> Sistem hanya memberi saran. Tidak ada perintah yang dikirim ke VESC.
> Angka strategi adalah prediksi model dan belum diverifikasi di kendaraan.

Mulai cepat (Windows PowerShell):

```powershell
cd Machine_Learning
py -3.10 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu; pip install -r requirements.txt
python main.py demo          # demo dengan data SINTETIS, ±30 detik
python -m pytest -q tests
```

README lama (klaim historis yang tidak dapat direproduksi) dipindah ke `Machine_Learning/legacy/README_root_lama.md`.
