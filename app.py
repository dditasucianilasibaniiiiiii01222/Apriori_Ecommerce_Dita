
import streamlit as st
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Analisis Apriori E-Commerce",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Analisis Pola Pembelian E-Commerce")
st.write("Analisis pola pembelian konsumen menggunakan Algoritma Apriori.")

# Membaca dataset otomatis
@st.cache_data
def load_data():
    return pd.read_csv(
        "OnlineRetail.csv.gz",
        compression="gzip",
        encoding="ISO-8859-1"
    )

df = load_data()

# Membersihkan data
data = df.dropna(subset=["Description"]).drop_duplicates()
data = data[~data["InvoiceNo"].astype(str).str.startswith("C")]
data = data[data["Quantity"] > 0]
data = data[data["UnitPrice"] > 0]

# Membuat basket transaksi
basket = data.groupby(["InvoiceNo", "Description"])["Quantity"].sum().unstack(fill_value=0)
basket = basket.map(lambda x: x > 0)

# Analisis Apriori
itemsets = apriori(
    basket,
    min_support=0.01,
    use_colnames=True,
    max_len=3
)

rules = association_rules(
    itemsets,
    metric="confidence",
    min_threshold=0.30
)

rules = rules.sort_values("lift", ascending=False)

# Ringkasan
c1, c2, c3 = st.columns(3)

c1.metric("Jumlah Transaksi", len(basket))
c2.metric("Frequent Itemsets", len(itemsets))
c3.metric("Aturan Asosiasi", len(rules))

st.divider()

# Tabel aturan asosiasi
st.subheader("📊 10 Aturan Asosiasi Terbaik")

hasil = rules.head(10).copy()

hasil["antecedents"] = hasil["antecedents"].apply(
    lambda x: ", ".join(x)
)

hasil["consequents"] = hasil["consequents"].apply(
    lambda x: ", ".join(x)
)

st.dataframe(
    hasil[["antecedents", "consequents", "support", "confidence", "lift"]],
    use_container_width=True
)

# Grafik
st.subheader("📈 Grafik Aturan Asosiasi Berdasarkan Lift")

fig, ax = plt.subplots(figsize=(10, 5))

ax.barh(
    hasil["antecedents"],
    hasil["lift"]
)

ax.set_xlabel("Nilai Lift")
ax.set_ylabel("Kombinasi Produk")
ax.invert_yaxis()

plt.tight_layout()

st.pyplot(fig)

# Kesimpulan
st.subheader("📝 Kesimpulan")

if not rules.empty:
    st.write(
        "Hasil analisis menunjukkan adanya hubungan pembelian "
        "antarproduk berdasarkan nilai support, confidence, dan lift. "
        "Nilai lift yang tinggi menunjukkan hubungan asosiasi "
        "antarproduk yang kuat dalam transaksi konsumen."
    )

# Download hasil aturan
csv = rules.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Hasil Aturan Asosiasi",
    data=csv,
    file_name="hasil_apriori.csv",
    mime="text/csv"
)
