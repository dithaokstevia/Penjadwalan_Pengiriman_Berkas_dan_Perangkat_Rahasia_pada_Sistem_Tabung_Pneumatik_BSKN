import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

st.set_page_config(page_title="Integer Goal Programming", layout="wide")
st.title("Optimisasi Pengiriman Kapsul (Preemptive Integer Goal Programming)")

# --- Sidebar: Pengaturan Batas & Target ---
st.sidebar.header("Parameter Kapsul & Target")
max_vol = st.sidebar.number_input("Hard 1: Maksimal Volume (cm³)", value=1200, step=50)
max_berat = st.sidebar.number_input("Hard 2: Maksimal Berat (g)", value=1000, step=50)
target_skor = st.sidebar.number_input("Soft 1 (P1): Target Skor", value=110, step=5)
target_vol = st.sidebar.number_input("Soft 2 (P2): Target Ruang Terisi (cm³)", value=1200, step=50)

st.subheader("1. Data Item & Stok Awal")
data_awal = pd.DataFrame({
    "Item": ["Item 1 (Berkas Sandi)", "Item 2 (Drive Satelit)", "Item 3 (Peta Taktis)", "Item 4 (Token Hardware)"],
    "Volume": [400, 350, 500, 250],
    "Berat": [300, 400, 350, 200],
    "Skor": [45, 40, 30, 20],
    "Stok": [6, 5, 4, 10],
})

df_input = st.data_editor(data_awal, use_container_width=True, hide_index=True)

if st.button("Hitung Optimisasi Semua Kloter", type="primary"):
    vol = df_input["Volume"].to_numpy(dtype=float)
    berat = df_input["Berat"].to_numpy(dtype=float)
    skor = df_input["Skor"].to_numpy(dtype=float)
    stok = df_input["Stok"].to_numpy(dtype=int)

    n_item = len(vol)
    # Variabel: [x1..xn, d1-, d1+, d2-, d2+]
    integrality = np.array([1] * n_item + [0, 0, 0, 0])

    hasil_kloter = []
    kloter = 1

    while stok.sum() > 0 and kloter <= 50:
        bounds = Bounds(
            lb=[0] * (n_item + 4),
            ub=list(stok) + [np.inf, np.inf, np.inf, np.inf]
        )

        A = np.array([
            list(vol) + [0, 0, 0, 0],       # Hard 1: Volume <= max_vol
            list(berat) + [0, 0, 0, 0],     # Hard 2: Berat <= max_berat
            list(skor) + [1, -1, 0, 0],     # Soft 1: Skor + d1- - d1+ = target_skor
            list(vol) + [0, 0, 1, -1],      # Soft 2: Vol + d2- - d2+ = target_vol
        ])
        lb_c = np.array([-np.inf, -np.inf, target_skor, target_vol])
        ub_c = np.array([max_vol, max_berat, target_skor, target_vol])

        # Tahap P1: Minimalkan d1-
        c1 = np.array([0] * n_item + [1, 0, 0, 0])
        res1 = milp(c=c1, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, lb_c, ub_c))

        if not res1.success:
            st.error(f"Gagal mencari solusi pada Kloter {kloter}. Cek kembali kapasitas dan ukuran item.")
            break

        d1_min = round(res1.x[n_item], 6)

        # Tahap P2: Minimalkan d2- dengan menjaga d1- <= d1_min
        baris_kunci = np.array([0] * n_item + [1, 0, 0, 0])
        A2 = np.vstack([A, baris_kunci])
        lb_c2 = np.append(lb_c, 0)
        ub_c2 = np.append(ub_c, d1_min)

        c2 = np.array([0] * n_item + [0, 0, 1, 0])
        res2 = milp(c=c2, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A2, lb_c2, ub_c2))

        kirim = np.round(res2.x[:n_item]).astype(int)
        if kirim.sum() == 0:
            st.warning("Tidak ada item yang bisa dimuat lagi ke dalam kapsul.")
            break

        stok = stok - kirim
        hasil_kloter.append({
            "Kloter": kloter,
            "Item 1": kirim[0],
            "Item 2": kirim[1],
            "Item 3": kirim[2],
            "Item 4": kirim[3],
            "Total Volume": int(kirim @ vol),
            "Total Berat": int(kirim @ berat),
            "Total Skor": int(kirim @ skor),
            "Kurang Skor (d1-)": int(round(res2.x[n_item])),
            "Ruang Kosong (d2-)": int(round(res2.x[n_item + 2])),
            "Sisa Stok": str(stok.tolist()),
        })
        kloter += 1

    if hasil_kloter:
        st.subheader("2. Hasil Jadwal Pengiriman per Kloter")
        df_hasil = pd.DataFrame(hasil_kloter)
        st.dataframe(df_hasil, use_container_width=True, hide_index=True)

        c1_col, c2_col, c3_col = st.columns(3)
        c1_col.metric("Total Kloter", len(df_hasil))
        c2_col.metric("Total Unit Terkirim", int(df_hasil[["Item 1", "Item 2", "Item 3", "Item 4"]].to_numpy().sum()))
        c3_col.metric("Total Skor Keseluruhan", int(df_hasil["Total Skor"].sum()))
