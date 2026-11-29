
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Analisis Apriori E-Commerce",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Analisis Pola Pembelian Konsumen")
st.subheader("Menggunakan Algoritma Apriori pada Transaksi E-Commerce")

st.write(
    "Aplikasi ini digunakan untuk menganalisis pola pembelian "
    "konsumen berdasarkan dataset Online Retail."
)

st.divider()

# ==========================================
# 2. SIDEBAR
# ==========================================

st.sidebar.header("Pengaturan Apriori")

min_support = st.sidebar.slider(
    "Minimum Support",
    min_value=0.001,
    max_value=0.10,
    value=0.01,
    step=0.001
)

min_confidence = st.sidebar.slider(
    "Minimum Confidence",
    min_value=0.10,
    max_value=1.00,
    value=0.30,
    step=0.05
)

max_len = st.sidebar.selectbox(
    "Maksimum Kombinasi Produk",
    options=[2, 3, 4],
    index=1
)

# ==========================================
# 3. UPLOAD DATASET
# ==========================================

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Pilih file OnlineRetail.csv",
    type=["csv"]
)

if uploaded_file is not None:

    if st.button("Mulai Analisis Apriori", type="primary"):

        try:
            with st.spinner("Membaca dan membersihkan dataset..."):

                try:
                    df = pd.read_csv(uploaded_file, encoding="ISO-8859-1")
                except UnicodeDecodeError:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file)

                required_columns = [
                    "InvoiceNo", "StockCode", "Description",
                    "Quantity", "InvoiceDate", "UnitPrice",
                    "CustomerID", "Country"
                ]

                missing_columns = [
                    col for col in required_columns
                    if col not in df.columns
                ]

                if missing_columns:
                    st.error(
                        f"Kolom dataset tidak lengkap: {missing_columns}"
                    )
                    st.stop()

                # ==========================================
                # 4. PREPROCESSING DATA
                # ==========================================

                data_clean = df.copy()
                jumlah_awal = len(data_clean)

                # Menghapus data Description kosong
                data_clean = data_clean.dropna(
                    subset=["Description"]
                )

                # Menghapus data duplikat
                data_clean = data_clean.drop_duplicates()

                # Menghapus transaksi yang dibatalkan
                data_clean = data_clean[
                    ~data_clean["InvoiceNo"]
                    .astype(str).str.startswith("C")
                ]

                # Menghapus Quantity tidak valid
                data_clean = data_clean[
                    data_clean["Quantity"] > 0
                ]

                # Menghapus UnitPrice tidak valid
                data_clean = data_clean[
                    data_clean["UnitPrice"] > 0
                ]

                jumlah_bersih = len(data_clean)

            st.success("Pre-processing data berhasil!")

            # ==========================================
            # 5. HASIL PEMBERSIHAN DATA
            # ==========================================

            st.header("2. Hasil Pembersihan Data")

            col1, col2, col3 = st.columns(3)

            col1.metric("Data Awal", f"{jumlah_awal:,}")
            col2.metric("Data Setelah Dibersihkan", f"{jumlah_bersih:,}")
            col3.metric(
                "Data Dihapus",
                f"{jumlah_awal - jumlah_bersih:,}"
            )

            st.write("Ringkasan data setelah dibersihkan:")

            st.dataframe(
                data_clean.head(10),
                use_container_width=True
            )

            st.download_button(
                "Download Data Bersih",
                data=data_clean.to_csv(index=False).encode("utf-8"),
                file_name="data_online_retail_bersih.csv",
                mime="text/csv"
            )

            # ==========================================
            # 6. TRANSFORMASI BASKET
            # ==========================================

            with st.spinner("Mengubah data menjadi basket..."):

                basket = data_clean.groupby(
                    ["InvoiceNo", "Description"]
                )["Quantity"].sum().unstack(fill_value=0)

                basket_binary = (
                    basket > 0
                ).astype(pd.SparseDtype(bool, False))

            st.header("3. Transformasi Data Basket")

            col1, col2 = st.columns(2)

            col1.metric("Jumlah Transaksi", f"{basket_binary.shape[0]:,}")
            col2.metric("Jumlah Produk", f"{basket_binary.shape[1]:,}")

            st.write("Contoh hasil transformasi basket:")

            st.dataframe(
                basket_binary.sparse.to_dense().head(10),
                use_container_width=True
            )

            # ==========================================
            # 7. ALGORITMA APRIORI
            # ==========================================

            with st.spinner("Menjalankan algoritma Apriori..."):

                frequent_itemsets = apriori(
                    basket_binary,
                    min_support=min_support,
                    use_colnames=True,
                    max_len=max_len,
                    low_memory=True
                )

            st.header("4. Hasil Frequent Itemsets")

            st.metric(
                "Jumlah Frequent Itemsets",
                f"{len(frequent_itemsets):,}"
            )

            if frequent_itemsets.empty:
                st.warning(
                    "Tidak ditemukan frequent itemsets. "
                    "Coba turunkan nilai Minimum Support."
                )
                st.stop()

            st.dataframe(
                frequent_itemsets.sort_values(
                    "support", ascending=False
                ),
                use_container_width=True
            )

            # ==========================================
            # 8. ASSOCIATION RULES
            # ==========================================

            st.header("5. Hasil Association Rules")

            rules = association_rules(
                frequent_itemsets,
                metric="confidence",
                min_threshold=min_confidence
            )

            if rules.empty:
                st.warning(
                    "Tidak ditemukan aturan asosiasi. "
                    "Coba turunkan Minimum Confidence atau Minimum Support."
                )
                st.stop()

            st.metric(
                "Jumlah Association Rules",
                f"{len(rules):,}"
            )

            # Mengubah kombinasi produk menjadi teks
            rules_display = rules.copy()

            rules_display["antecedents"] = rules_display[
                "antecedents"
            ].apply(lambda x: ", ".join(sorted(x)))

            rules_display["consequents"] = rules_display[
                "consequents"
            ].apply(lambda x: ", ".join(sorted(x)))

            kolom_hasil = [
                "antecedents",
                "consequents",
                "support",
                "confidence",
                "lift"
            ]

            rules_display = rules_display[kolom_hasil]

            rules_display = rules_display.sort_values(
                "lift", ascending=False
            )

            st.dataframe(
                rules_display,
                use_container_width=True
            )

            st.download_button(
                "Download Hasil Association Rules",
                data=rules_display.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="hasil_association_rules.csv",
                mime="text/csv"
            )

            # ==========================================
            # 9. VISUALISASI
            # ==========================================

            st.header("6. Visualisasi Hasil Analisis")

            top10 = rules_display.head(10)

            st.subheader("10 Aturan Asosiasi Terbaik Berdasarkan Lift")

            st.dataframe(
                top10,
                use_container_width=True
            )

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.bar(
                range(len(top10)),
                top10["confidence"]
            )

            ax.set_title("Top 10 Association Rules Berdasarkan Confidence")
            ax.set_xlabel("Aturan Asosiasi")
            ax.set_ylabel("Confidence")
            ax.set_xticks(range(len(top10)))
            ax.set_xticklabels(
                [str(i + 1) for i in range(len(top10))]
            )

            st.pyplot(fig)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.bar(
                range(len(top10)),
                top10["lift"]
            )

            ax.set_title("Top 10 Association Rules Berdasarkan Lift")
            ax.set_xlabel("Aturan Asosiasi")
            ax.set_ylabel("Lift")
            ax.set_xticks(range(len(top10)))
            ax.set_xticklabels(
                [str(i + 1) for i in range(len(top10))]
            )

            st.pyplot(fig)
            plt.close(fig)

            # ==========================================
            # 10. KESIMPULAN
            # ==========================================

            st.header("7. Kesimpulan")

            aturan_terbaik = rules_display.iloc[0]

            st.write(
                f"Dari hasil analisis ditemukan "
                f"{len(frequent_itemsets):,} frequent itemsets "
                f"dan {len(rules):,} association rules."
            )

            st.write(
                "Aturan asosiasi dengan nilai Lift tertinggi adalah:"
            )

            st.success(
                f"Jika konsumen membeli "
                f"{aturan_terbaik['antecedents']}, "
                f"maka produk yang berkaitan adalah "
                f"{aturan_terbaik['consequents']}."
            )

            st.write(
                f"Support: {aturan_terbaik['support']:.4f} | "
                f"Confidence: {aturan_terbaik['confidence']:.4f} | "
                f"Lift: {aturan_terbaik['lift']:.4f}"
            )

            st.success("Analisis Apriori selesai!")

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")

else:
    st.info(
        "Silakan upload dataset OnlineRetail.csv terlebih dahulu "
        "untuk memulai analisis."
    )
