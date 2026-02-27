import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Analisis Tes Siswa", layout="wide")
st.title("📊 Dashboard Lengkap Analisis Hasil Tes Siswa")

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_excel("data_simulasi_50_siswa_20_soal (1).xlsx")
data = df.select_dtypes(include=np.number)

jumlah_siswa = len(df)
jumlah_soal = data.shape[1]

# ==========================================================
# KPI UTAMA
# ==========================================================
rata_kelas = data.mean().mean()

col1, col2, col3 = st.columns(3)
col1.metric("👥 Jumlah Siswa", jumlah_siswa)
col2.metric("📝 Jumlah Soal", jumlah_soal)
col3.metric("📈 Rata-rata Skor", f"{rata_kelas:.2f}")

st.divider()

# ==========================================================
# 1️⃣ DISTRIBUSI NILAI SISWA
# ==========================================================
st.header("1️⃣ Distribusi Nilai Siswa")

total_skor = data.sum(axis=1)

fig1, ax1 = plt.subplots()
ax1.hist(total_skor, bins=10)
ax1.set_xlabel("Total Skor")
ax1.set_ylabel("Jumlah Siswa")

st.pyplot(fig1)

st.divider()

# ==========================================================
# 2️⃣ ANALISIS BUTIR SOAL
# ==========================================================
st.header("2️⃣ Analisis Butir Soal")

mean_per_soal = data.mean()

fig2, ax2 = plt.subplots(figsize=(10,4))
ax2.bar(mean_per_soal.index, mean_per_soal.values)
ax2.set_xticklabels(mean_per_soal.index, rotation=90)
ax2.set_ylabel("Rata-rata Skor")

st.pyplot(fig2)

# ==========================================================
# 3️⃣ TINGKAT KESUKARAN
# ==========================================================
st.subheader("📌 Tingkat Kesukaran Soal")

def kategori_kesukaran(x):
    if x >= 0.7:
        return "Mudah"
    elif x >= 0.3:
        return "Sedang"
    else:
        return "Sulit"

kesukaran = mean_per_soal.apply(kategori_kesukaran)

tabel_kesukaran = pd.DataFrame({
    "Rata-rata": mean_per_soal,
    "Kategori": kesukaran
})

st.dataframe(tabel_kesukaran)

st.divider()

# ==========================================================
# 4️⃣ ANALISIS GAP
# Target diasumsikan skor maksimal = 1
# ==========================================================
st.header("4️⃣ Analisis GAP (Target vs Realisasi)")

target = 1
gap = target - mean_per_soal
prioritas = gap.idxmax()

fig_gap, ax_gap = plt.subplots(figsize=(10,4))
ax_gap.bar(gap.index, gap.values)
ax_gap.set_ylabel("Nilai GAP")
ax_gap.set_xticklabels(gap.index, rotation=90)

st.pyplot(fig_gap)
st.info(f"📌 Soal prioritas perbaikan: **{prioritas}**")

st.divider()

# ==========================================================
# 5️⃣ KORELASI ANTAR SOAL
# ==========================================================
st.header("5️⃣ Korelasi Antar Soal")

corr = data.corr()

fig_corr, ax_corr = plt.subplots(figsize=(8,6))
im = ax_corr.imshow(corr, vmin=-1, vmax=1)
plt.colorbar(im, ax=ax_corr)

ax_corr.set_xticks(range(len(corr.columns)))
ax_corr.set_yticks(range(len(corr.columns)))
ax_corr.set_xticklabels(corr.columns, rotation=90)
ax_corr.set_yticklabels(corr.columns)

st.pyplot(fig_corr)

st.divider()

# ==========================================================
# 6️⃣ REGRESI LINEAR BERGANDA
# Soal terakhir sebagai variabel dependen
# ==========================================================
st.header("6️⃣ Analisis Regresi Linear Berganda")

X = sm.add_constant(data.iloc[:, 0:-1])
y = data.iloc[:, -1]

model = sm.OLS(y, X).fit()
coef = model.params[1:]
r2 = model.rsquared

fig_reg, ax_reg = plt.subplots(figsize=(10,4))
ax_reg.bar(coef.index, coef.values)
ax_reg.axhline(0, linestyle="--")
ax_reg.set_xticklabels(coef.index, rotation=90)

st.pyplot(fig_reg)
st.info(f"📈 Nilai R²: **{r2:.2f}**")
st.success(f"🔑 Variabel paling berpengaruh: **{coef.abs().idxmax()}**")

st.divider()

# ==========================================================
# 7️⃣ SEGMENTASI SISWA (CLUSTER)
# ==========================================================
st.header("7️⃣ Segmentasi Kemampuan Siswa")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster = kmeans.fit_predict(X_scaled)

df_cluster = df.copy()
df_cluster["Cluster"] = cluster

cluster_mean = df_cluster.groupby("Cluster")[data.columns].mean()
cluster_mean["Rata-rata"] = cluster_mean.mean(axis=1)
cluster_mean = cluster_mean.sort_values("Rata-rata", ascending=False)

fig_cluster, ax_cluster = plt.subplots()
cluster_mean["Rata-rata"].plot(kind="bar", ax=ax_cluster)
ax_cluster.set_ylabel("Rata-rata Skor")

st.pyplot(fig_cluster)
st.dataframe(cluster_mean)

st.success("✅ Dashboard Analisis Super Lengkap Siap Digunakan 🚀")