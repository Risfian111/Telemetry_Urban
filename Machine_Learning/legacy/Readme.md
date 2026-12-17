# Machine Learning for Telemetry & Race Strategy

Proyek ini menggunakan **Physics-Informed Neural Network (PINN)** dan **Genetic Algorithm (GA)** untuk analisis telemetri kendaraan serta optimalisasi strategi balap.

## 📁 Struktur Proyek
Machine_Learning/
├── ai_server.py # Server AI untuk real-time inference
├── cleaning_otomatis.py # Preprocessing & cleaning data telemetri
├── train_pinn.py # Training Physics-Informed Neural Network
├── test_ai.py # Testing & validasi model
├── race_strategy_ga.py # Genetic Algorithm untuk strategi balap
├── coba_hasil.py # Script eksperimen (tidak untuk produksi)
├── dataset_telemetry_gabungan_bersih.csv # Dataset utama (clean)
├── otak_telemetri_pinn.pth # Model PINN yang sudah dilatih
└── pycache/ # Cache Python (diabaikan)


## 🚀 Fitur Utama

- **Preprocessing otomatis** data telemetri (kecepatan, RPM, suhu, posisi gas/rem)
- **Training PINN** dengan constraint fisika kendaraan
- **Inference real-time** melalui AI server
- **Optimasi strategi balap** dengan Genetic Algorithm (pit stop, manajemen ban, konsumsi bahan bakar)
- **Testing & evaluasi** performa model

## 📦 Requirements

Install dependencies dengan:

```bash
pip install torch numpy pandas scipy matplotlib scikit-learn tqdm

Atau jika menggunakan requirements.txt (disarankan):

bash
pip install -r requirements.txt
Contoh requirements.txt:

text
torch>=2.0.0
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
tqdm>=4.65.0

🧠 Cara Penggunaan
1. Membersihkan Data
bash
python cleaning_otomatis.py
2. Training Model PINN
bash
python train_pinn.py
3. Menjalankan AI Server
bash
python ai_server.py
4. Testing Model
bash
python test_ai.py
5. Optimasi Strategi Balap
bash
python race_strategy_ga.py
📊 Dataset
Dataset berisi telemetri kendaraan dengan kolom (contoh):

timestamp - Waktu sampling

speed_kmh - Kecepatan (km/h)

rpm - Revolutions per minute

throttle_percent - Posisi pedal gas (%)

brake_pressure - Tekanan rem (bar)

steering_angle - Sudut setir (derajat)

fuel_consumption - Konsumsi bahan bakar (L/100km)

tire_temp_celsius - Suhu ban (°C)

Catatan: Dataset sudah dibersihkan (dataset_telemetry_gabungan_bersih.csv)

🧪 Evaluasi Model
Metrik yang digunakan:

MSE (Mean Squared Error) untuk prediksi

Physics loss untuk constraint fisika

R² Score untuk akurasi

📈 Hasil yang Diharapkan
Model dapat memprediksi perilaku kendaraan berdasarkan data historis

Strategi balap optimal (timing pit stop, manajemen ban)

Real-time inference dengan latency < 10ms

🛠️ Pengembangan Lebih Lanjut
Implementasi LSTM-GNN hybrid

Real-time dashboard (Streamlit/Grafana)

Simulasi balap end-to-end

Dukungan multiple vehicle telemetry

📝 Catatan
File coba_hasil.py hanya untuk eksperimen, jangan digunakan di produksi

Model otak_telemetri_pinn.pth dihasilkan dari train_pinn.py

Folder __pycache__/ diabaikan oleh Git

📄 Lisensi
MIT atau sesuai kebutuhan proyek Anda.

👥 Kontributor
Nama Anda / Tim Proyek

📧 Kontak
Email: [your.email@example.com]

Catatan: Pastikan dataset sudah tersedia sebelum menjalankan train_pinn.py.

text

## Cara menyimpan file ini:

1. Buat file baru bernama `README.md` di **root folder proyek** Anda (selevel dengan folder `Machine_Learning/`).

2. Copy-paste kode di atas ke dalam file.

3. **Sesuaikan** sesuai kebutuhan:
   - Ganti `your.email@example.com` dengan email Anda
   - Ganti nama kontributor jika perlu
   - Sesuaikan lisensi
   - Tambahkan screenshot atau diagram jika ada

## Tips tambahan:

- Gunakan **badges** jika ingin terlihat profesional:
  ```markdown
  ![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
  ![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
Simpan screenshot hasil training di folder docs/images/ jika ada
