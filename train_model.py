import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import os

# 1. Bikin folder 'model' kalau belum ada
if not os.path.exists('model'):
    os.makedirs('model')

print("Membaca dataset...")
# 2. Baca dataset
df = pd.read_csv('dataset/store_customers.csv') # Pastikan file lu ada di folder dataset ya bre

# 3. Data Preprocessing (Pembersihan)
print("Membersihkan data...")
# Kita ambil kolom yang dibutuhin aja (Pendapatan dan Skor Pengeluaran)
# Karena ada data kosong (NaN), kita hapus dulu baris yang kosong biar model gak error
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].dropna()

# 4. Standarisasi (Scaling) Data
print("Melakukan scaling data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Melatih Model K-Means
# Berdasarkan riset (Elbow Method) untuk dataset ini, jumlah cluster ideal biasanya 5.
print("Melatih algoritma K-Means dengan 5 cluster...")
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
kmeans.fit(X_scaled)

# 6. Menyimpan model dan scaler
print("Menyimpan model ke folder 'model'...")
joblib.dump(kmeans, 'model/kmeans_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')

print("Selesai! Model berhasil dilatih dan disimpan.")