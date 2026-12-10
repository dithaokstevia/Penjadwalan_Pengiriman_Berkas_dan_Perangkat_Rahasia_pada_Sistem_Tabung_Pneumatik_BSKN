import itertools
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
    "Item": [
        "Item 1 (Berkas Sandi)",
        "Item 2 (Drive Satelit)",
        "Item 3 (Peta Taktis)",
        "Item 4 (Token Hardware)",
    ],
    "Volume": [400, 350, 500, 250],
    "Berat": [300, 400, 350, 200],
    "Skor": [45, 40, 30, 20],
    "Stok": [6, 5, 4, 10],
})

df_input = st.data_editor(data_awal, use_container_width=True, hide_index=True)

if st.button("Tampilkan Semua Kemungkinan & Hitung Kloter", type="primary"):
    vol = df_input["Volume"].to_numpy(dtype=float)
    berat = df_input["Berat"].to_numpy(dtype=float)
    skor = df_input["Skor"].to_numpy(dtype=float)
    stok_awal = df_input["Stok"].to_numpy(dtype=int)
    n_item = len(vol)

    # ==========================================================
    # BAGIAN A: CARI SEMUA KEMUNGKINAN KOMBINASI YANG LAYAK
    # ==========================================================
    batas_per_item = []
    for i in range(n_item):
        maks_v = int(max_vol // vol[i]) if vol[i] > 0 else int(stok_awal[i])
        maks_b = int(max_berat // berat[i]) if berat[i] > 0 else int(stok_awal[i])
        batas_per_item.append(min(int(stok_awal[i]), maks_v, maks_b))

    semua_kemungkinan = []
    for komb in itertools.product(*(range(b + 1) for b in batas_per_item)):
        if sum(komb) == 0:
            continue
        x_arr = np.array(komb, dtype=float)
        v = int(x_arr @ vol)
        b = int(x_arr @ berat)
        if v <= max_vol and b <= max_berat:
            s = int(x_arr @ skor)
            d1_min = max(0, int(target_skor - s))
            d2_min = max(0, int(target_vol - v))
            semua_kemungkinan.append({
                "Kombinasi": str(list(komb)),
                "Item 1": komb[0],
                "Item 2": komb[1],
                "Item 3": komb[2],
                "Item 4": komb[3],
                "Total Volume": v,
                "Total Berat": b,
                "Total Skor": s,
                "Kurang Skor (d1-)": d1_min,
                "Ruang Kosong (d2-)": d2_min,
            })

    df_kemungkinan = pd.DataFrame(semua_kemungkinan)
    if not df_kemungkinan.empty:
        df_kemungkinan = df_kemungkinan.sort_values(
            by=["Kurang Skor (d1-)", "Ruang Kosong (d2-)", "Total Skor"],
            ascending=[True, True, False],
        ).reset_index(drop=True)
        df_kemungkinan.insert(0, "Peringkat", range(1, len(df_kemungkinan) + 1))

    st.subheader(f"2. Semua Kemungkinan Kombinasi Layak ({len(df_kemungkinan)} Kombinasi)")
    st.caption("Diurutkan dari kombinasi terbaik: kekurangan skor (d1-) terkecil, lalu ruang kosong (d2-) terkecil.")
    st.dataframe(df_kemungkinan, use_container_width=True, hide_index=True)

    # ==========================================================
    # BAGIAN B: KEPUTUSAN AKHIR PER KLOTER (MILP P1 -> P2)
    # ==========================================================
    stok = stok_awal.copy()
    integrality = np.array([1] * n_item + [0, 0, 0, 0])
    hasil_kloter = []
    kloter = 1

    while stok.sum() > 0 and kloter <= 50:
        bounds = Bounds(
            lb=[0] * (n_item + 4),
            ub=list(stok) + [np.inf, np.inf, np.inf, np.inf],
        )

        A = np.array([
            list(vol) + [0, 0, 0, 0],     # Hard 1: Volume <= max_vol
            list(berat) + [0, 0, 0, 0],   # Hard 2: Berat <= max_berat
            list(skor) + [1, -1, 0, 0],   # Soft 1: Skor + d1- - d1+ = target_skor
            list(vol) + [0, 0, 1, -1],    # Soft 2: Vol + d2- - d2+ = target_vol
        ])
        lb_c = np.array([-np.inf, -np.inf, target_skor, target_vol])
        ub_c = np.array([max_vol, max_berat, target_skor, target_vol])

        # Tahap P1: Minimalkan d1-
        c1 = np.array([0] * n_item + [1, 0, 0, 0])
        res1 = milp(c=c1, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, lb_c, ub_c))

        if not res1.success:
            st.error(f"Gagal mencari solusi pada Kloter {kloter}.")
            break

        d1_min_val = round(res1.x[n_item], 6)

        # Tahap P2: Minimalkan d2- sambil menjaga d1- <= d1_min_val
        baris_kunci = np.array([0] * n_item + [1, 0, 0, 0])
        A2 = np.vstack([A, baris_kunci])
        lb_c2 = np.append(lb_c, 0)
        ub_c2 = np.append(ub_c, d1_min_val)

        c2 = np.array([0] * n_item + [0, 0, 1, 0])
        res2 = milp(c=c2, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A2, lb_c2, ub_c2))

        kirim = np.round(res2.x[:n_item]).astype(int)
        if kirim.sum() == 0:
            st.warning("Tidak ada item yang bisa dimuat lagi ke dalam kapsul.")
            break

        stok = stok - kirim
        hasil_kloter.append({
            "Kloter": f"Kloter {kloter}",
            "Kombinasi Dipakai": str(kirim.tolist()),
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
        st.subheader("3. Keputusan Akhir: Kombinasi yang Dipakai per Kloter")
        df_hasil = pd.DataFrame(hasil_kloter)
        st.dataframe(df_hasil, use_container_width=True, hide_index=True)

        c1_col, c2_col, c3_col = st.columns(3)
        c1_col.metric("Total Kloter", len(df_hasil))
        c2_col.metric("Total Unit Terkirim", int(df_hasil[["Item 1", "Item 2", "Item 3", "Item 4"]].to_numpy().sum()))
        c3_col.metric("Total Skor Keseluruhan", int(df_hasil["Total Skor"].sum()))
