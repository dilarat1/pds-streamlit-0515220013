import pandas as pd
import streamlit as st

# ---------------------------------------------------------------
# Sayfa ayarları
# ---------------------------------------------------------------
st.set_page_config(page_title="Pirinç Çeşidi Sınıflandırma", layout="wide")


# Veriyi bir kere okuyup önbellekte tutar (uygulama hızlı kalır)
@st.cache_data
def load_data():
    return pd.read_csv("data/rice.csv")


df = load_data()
TARGET = "Class"
FEATURES = [c for c in df.columns if c != TARGET]

st.title("🌾 Pirinç Çeşidi Sınıflandırma Uygulaması")
st.caption("Veri Bilimi İçin Programlama – Dönem Projesi")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1 - Veriye Genel Bakış",
        "2 - Veri Görselleştirme",
        "3 - Veri Ön İşleme",
        "4 - Özellik Önemi",
        "5 - Sınıflandırma Modeli",
        "6 - Tahmin Yap",
    ]
)

# ---------------------------------------------------------------
# SEKME 1 - Veriye Genel Bakış
# ---------------------------------------------------------------
with tab1:
    st.header("Veriye Genel Bakış")

    st.subheader("Veri seti ve problem")
    st.markdown(
        """
**Veri seti:** Rice (Cammeo and Osmancik)
**Kaynak:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik)
(Cinar, I. ve Koklu, M., 2019, Selçuk Üniversitesi). Lisans: CC BY 4.0.

**Problem:** Bir pirinç tanesinin şekil ölçülerine bakarak hangi çeşit olduğunu
(Cammeo veya Osmancik) tahmin edebilir miyiz?

**Neden önemli?** Pirinç, dünyada çok sayıda insanın temel besin kaynağıdır ve
Türkiye'de sertifikalı olarak yetiştirilen çeşitleri vardır. Çeşit ayrımı kalite
kontrolü ve ürün sınıflandırması için gereklidir. Görüntüden ölçülen şekil
özellikleriyle çeşidi otomatik tahmin edebilen bir model, üreticilere ve gıda
işleyen tesislere hızlı ve düşük maliyetli bir kontrol imkânı sağlayabilir.
"""
    )

    st.subheader("Satırlar, hedef ve yordayıcı değişkenler")
    st.markdown(
        f"""
- **Her satır** bir pirinç tanesini temsil eder (görüntüsünden ölçülmüştür).
- **Hedef değişken:** `{TARGET}` (pirinç çeşidi: Cammeo / Osmancik).
- **Yordayıcı değişkenler:** {len(FEATURES)} adet sayısal şekil özelliği.
"""
    )

    aciklamalar = pd.DataFrame(
        {
            "Değişken": [
                "Area",
                "Perimeter",
                "Major_Axis_Length",
                "Minor_Axis_Length",
                "Eccentricity",
                "Convex_Area",
                "Extent",
            ],
            "Anlamı": [
                "Tanenin sınırları içindeki piksel sayısı (alan)",
                "Tanenin çevre uzunluğu",
                "Tanenin en uzun ekseni",
                "Tanenin en kısa ekseni",
                "Tanenin ne kadar yuvarlak olduğunu gösteren ölçü",
                "Tanenin etrafındaki en küçük dışbükey kabuğun piksel sayısı",
                "Tanenin kapladığı alanın, onu çevreleyen dikdörtgene oranı",
            ],
        }
    )
    st.table(aciklamalar)

    st.subheader("Verinin önizlemesi")
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Satır sayısı", df.shape[0])
    with col2:
        st.metric("Sütun sayısı", df.shape[1])

    st.subheader("Veri tipleri")
    st.dataframe(df.dtypes.astype(str).rename("Veri tipi").to_frame())

    st.subheader("Özet istatistikler (describe)")
    st.dataframe(df.describe().T, use_container_width=True)

    st.subheader("Eksik değer kontrolü")
    toplam_eksik = int(df.isna().sum().sum())
    if toplam_eksik == 0:
        st.success("Veri setinde eksik değer yoktur.")
    else:
        st.warning(f"Toplam {toplam_eksik} eksik değer var.")
        st.dataframe(df.isna().sum().rename("Eksik değer sayısı").to_frame())

    st.subheader("Hedef değişkenin sınıf dağılımı")
    sayilar = df[TARGET].value_counts()
    yuzdeler = (sayilar / len(df) * 100).round(1)

    col_a, col_b = st.columns(2)
    with col_a:
        st.dataframe(
            pd.DataFrame({"Tane sayısı": sayilar, "Yüzde (%)": yuzdeler})
        )
    with col_b:
        st.bar_chart(sayilar)

    en_buyuk = sayilar.idxmax()
    en_kucuk = sayilar.idxmin()
    st.write(
        f"En çok örnek **{en_buyuk}** sınıfında ({sayilar.max()} tane, "
        f"%{yuzdeler.max()}), en az örnek **{en_kucuk}** sınıfındadır "
        f"({sayilar.min()} tane, %{yuzdeler.min()}). Sınıflar tamamen eşit "
        "değildir ama aralarındaki fark büyük de değildir; bu yüzden sınıf "
        "dengesizliği ciddi bir sorun oluşturmuyor."
    )

# ---------------------------------------------------------------
# Diğer sekmeler: sonraki adımlarda doldurulacak
# ---------------------------------------------------------------
with tab2:
    st.info("Bu sekme sonraki adımda eklenecek.")
with tab3:
    st.info("Bu sekme sonraki adımda eklenecek.")
with tab4:
    st.info("Bu sekme sonraki adımda eklenecek.")
with tab5:
    st.info("Bu sekme sonraki adımda eklenecek.")
with tab6:
    st.info("Bu sekme sonraki adımda eklenecek.")
