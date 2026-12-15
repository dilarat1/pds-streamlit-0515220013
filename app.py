import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


@st.cache_resource
def train_model_and_artifacts(data: pd.DataFrame):
    """Veriyi eğitim/test olarak böler, özellik önemini ve kNN pipeline'ını eğitir."""
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Sekme 4 için sadece eğitim seti üzerinde Random Forest özellik önemi
    rf_selector = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_selector.fit(X_train, y_train)
    importance_df = (
        pd.DataFrame(
            {"Özellik": FEATURES, "Önem Skoru": rf_selector.feature_importances_}
        )
        .sort_values("Önem Skoru", ascending=False)
        .reset_index(drop=True)
    )

    # Sekme 5 ve 6 için veri sızıntısız (leakage-free) kNN Pipeline
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5)),
        ]
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    err = 1.0 - acc
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "importance_df": importance_df,
        "model": model,
        "accuracy": acc,
        "error_rate": err,
        "cm": cm,
        "classes": list(model.classes_),
    }


artifacts = train_model_and_artifacts(df)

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
    st.dataframe(df.head(20), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Satır sayısı", df.shape[0])
    with col2:
        st.metric("Sütun sayısı", df.shape[1])

    st.subheader("Veri tipleri")
    st.dataframe(df.dtypes.astype(str).rename("Veri tipi").to_frame())

    st.subheader("Özet istatistikler (describe)")
    st.dataframe(df.describe().T, width="stretch")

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
# SEKME 2 - Veri Görselleştirme
# ---------------------------------------------------------------
with tab2:
    st.header("Veri Görselleştirme")
    st.write(
        "Bu bölümde iki pirinç çeşidinin (**Cammeo** ve **Osmancik**) şekil "
        "özelliklerine göre nasıl ayrıldığını incelemek için üç farklı grafik türü kullanılmıştır."
    )

    # 1) Scatter Plot
    st.subheader("1. Saçılım Grafiği (Scatter Plot)")
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        x_var = st.selectbox(
            "X ekseni değişkeni:", FEATURES, index=2, key="scatter_x"
        )
    with sc_col2:
        y_var = st.selectbox(
            "Y ekseni değişkeni:", FEATURES, index=3, key="scatter_y"
        )

    chart_col1, text_col1 = st.columns([2, 1])
    with chart_col1:
        fig1, ax1 = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(
            data=df,
            x=x_var,
            y=y_var,
            hue=TARGET,
            alpha=0.65,
            palette="Set2",
            ax=ax1,
        )
        ax1.set_title(f"{x_var} ve {y_var} İlişkisi (Sınıfa Göre)")
        ax1.set_xlabel(x_var)
        ax1.set_ylabel(y_var)
        st.pyplot(fig1)
        plt.close(fig1)
    with text_col1:
        st.markdown("**Grafik Yorumu**")
        st.write(
            f"Bu saçılım grafiği seçilen **{x_var}** ve **{y_var}** değişkenlerinin "
            "iki pirinç çeşidi için nasıl dağıldığını gösterir. Varsayılan olarak "
            "`Major_Axis_Length` ve `Minor_Axis_Length` karşılaştırıldığında **Cammeo** "
            "tanelerinin daha uzun ana eksene sahip olduğu, **Osmancik** tanelerinin ise "
            "daha küçük değerlerde yoğunlaştığı görülür. Sınıflar arasında belirgin bir "
            "ayrım bölgesi vardır ancak sınırda bir miktar örtüşme de gözlemlenir; bu da "
            "birden fazla özelliğin birlikte kullanılmasını önemli kılar."
        )

    st.divider()

    # 2) Box Plot
    st.subheader("2. Kutu Grafiği (Box Plot)")
    box_var = st.selectbox(
        "Sınıflar arasında karşılaştırılacak değişken:",
        FEATURES,
        index=0,
        key="box_var",
    )

    chart_col2, text_col2 = st.columns([2, 1])
    with chart_col2:
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        sns.boxplot(data=df, x=TARGET, y=box_var, palette="Set2", ax=ax2)
        ax2.set_title(f"{box_var} Değişkeninin Sınıflara Göre Dağılımı")
        ax2.set_xlabel("Pirinç Çeşidi (Class)")
        ax2.set_ylabel(box_var)
        st.pyplot(fig2)
        plt.close(fig2)
    with text_col2:
        st.markdown("**Grafik Yorumu**")
        st.write(
            f"Bu kutu grafiği **{box_var}** değişkeninin medyanını, çeyrekler arası "
            "yayılımını ve aykırı değerlerini iki sınıf için karşılaştırır. `Area` gibi "
            "boyut özelliklerinde **Cammeo** çeşidinin medyanı **Osmancik** çeşidine göre "
            "belirgin şekilde daha yüksektir. Her iki grupta da uçlarda az sayıda aykırı "
            "değer görülse de medyan farkı bu değişkenin sınıflandırmada güçlü bir ayırt "
            "edici olduğunu gösterir."
        )

    st.divider()

    # 3) Histogram
    st.subheader("3. Dağılım Grafiği (Histogram)")
    hist_var = st.selectbox(
        "Histogramı çizilecek değişken:", FEATURES, index=4, key="hist_var"
    )

    chart_col3, text_col3 = st.columns([2, 1])
    with chart_col3:
        fig3, ax3 = plt.subplots(figsize=(7, 4.5))
        sns.histplot(
            data=df,
            x=hist_var,
            hue=TARGET,
            kde=True,
            element="step",
            palette="Set2",
            ax=ax3,
        )
        ax3.set_title(f"{hist_var} Değişkeninin Histogramı")
        ax3.set_xlabel(hist_var)
        ax3.set_ylabel("Frekans (Tane Sayısı)")
        st.pyplot(fig3)
        plt.close(fig3)
    with text_col3:
        st.markdown("**Grafik Yorumu**")
        st.write(
            f"Bu histogram **{hist_var}** değişkeninin frekans dağılımını sınıflara göre "
            "gösterir. Örneğin `Eccentricity` incelendiğinde **Cammeo** tanelerinin daha "
            "yüksek eksantriklik (daha uzun/ince form) değerlerine kaydığı, **Osmancik** "
            "tanelerinin ise daha yuvarlak forma yakın kaldığı görülür. Tek başına "
            "dağılımlar kısmen örtüşse de şekil ve boyut özellikleri birleştiğinde sınıflar "
            "yüksek doğrulukla ayrılabilir."
        )

# ---------------------------------------------------------------
# SEKME 3 - Veri Ön İşleme
# ---------------------------------------------------------------
with tab3:
    st.header("Veri Ön İşleme")

    st.subheader("1. Eksik Değer Kontrolü")
    st.success(
        "Veri setinde toplam **0 eksik değer** bulunmaktadır. Bu nedenle herhangi bir "
        "doldurma (imputation) işlemi uygulanmasına gerek yoktur."
    )

    st.subheader("2. Korelasyon Analizi (Isı Haritası)")
    corr_matrix = df[FEATURES].corr()

    corr_col1, corr_col2 = st.columns([2, 1])
    with corr_col1:
        fig_corr, ax_corr = plt.subplots(figsize=(7.5, 5.5))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            ax=ax_corr,
        )
        ax_corr.set_title("Sayısal Özellikler Arası Korelasyon Isı Haritası")
        st.pyplot(fig_corr)
        plt.close(fig_corr)
    with corr_col2:
        st.markdown("**Korelasyon Yorumu**")
        st.write(
            "Isı haritasında boyut temelli özelliklerin kendi aralarında çok yüksek "
            "pozitif korelasyona sahip olduğu görülmektedir: örneğin `Area` ile "
            "`Convex_Area` (**0.999**), `Area` ile `Perimeter` (**0.97**) ve "
            "`Area` ile `Major_Axis_Length` (**0.90**). Buna karşılık `Extent` "
            "diğer değişkenlerle neredeyse ilişkisizdir (korelasyon -0.06 civarı). "
            "Bu durum boyut değişkenlerinin benzer bilgiyi taşıdığını gösterir."
        )

    st.divider()

    st.subheader("3. Ölçek Kontrolü (Scale Check) ve Standardizasyon")
    st.write(
        "Sayısal değişkenlerin değer aralıkları incelendiğinde çok büyük ölçek "
        "farkları görülmektedir: örneğin `Area` **7.551 – 18.913** ve `Convex_Area` "
        "**7.723 – 19.099** aralığında iken `Eccentricity` **0.78 – 0.95** ve "
        "`Extent` **0.50 – 0.86** aralığındadır."
    )

    # Önce / Sonra karşılaştırması (keşif amaçlı gösterim)
    scaler_demo = StandardScaler()
    df_scaled_demo = pd.DataFrame(
        scaler_demo.fit_transform(df[FEATURES]), columns=FEATURES
    )

    before_stats = df[FEATURES].agg(["min", "mean", "std", "max"]).T.round(3)
    after_stats = df_scaled_demo.agg(["min", "mean", "std", "max"]).T.round(3)

    b_col, a_col = st.columns(2)
    with b_col:
        st.markdown("**Ölçekleme Öncesi (Ham Değerler)**")
        st.dataframe(before_stats, width="stretch")
    with a_col:
        st.markdown("**Ölçekleme Sonrası (Z-score Standardizasyon)**")
        st.dataframe(after_stats, width="stretch")

    st.markdown("**Ölçek Kontrolü Kararı**")
    st.info(
        "**Karar: Standardizasyon (Z-score) GEREKLİDİR.**\n\n"
        "Sekme 5'te mesafe temelli bir algoritma olan **k-Nearest Neighbors (kNN)** "
        "kullanılacaktır. Ölçekleme yapılmazsa değeri binlerle ifade edilen `Area` ve "
        "`Convex_Area` değişkenleri Öklid mesafesini tek başına domine eder; `Eccentricity` "
        "ve `Extent` gibi 0–1 aralığındaki özelliklerin etkisi kaybolur. Standardizasyon "
        "ile tüm özellikler ortalama 0 ve standart sapma 1 olacak şekilde eşit ölçeğe getirilir."
    )

    st.warning(
        "**Veri Sızıntısı (Data Leakage) Notu:** Yukarıdaki tablo yalnızca keşif ve "
        "önce/sonra etkisini göstermek amacıyla tüm veri üzerinde çizilmiştir. "
        "Sekme 5'teki gerçek modellemede `StandardScaler` bir `Pipeline` içinde "
        "**yalnızca eğitim setine (`X_train`)** fit edilir; test setine ve Sekme 6'daki "
        "kullanıcı girdilerine ise aynı eğitim istatistikleriyle uygulanır."
    )

# ---------------------------------------------------------------
# SEKME 4 - Özellik Önemi
# ---------------------------------------------------------------
with tab4:
    st.header("Özellik Önemi (Feature Importance)")
    st.write(
        "Hangi şekil özelliklerinin pirinç çeşidini tahmin etmede en fazla katkı "
        "sağladığını belirlemek için **yalnızca eğitim seti (`X_train`, %80)** üzerinde "
        "**Random Forest Özellik Önemi (`feature_importances_`)** yöntemi uygulanmıştır. "
        "Tüm özellikler sayısal olduğu ve doğrusal olmayan sınırları da yakalayabildiği "
        "için bu yöntem tercih edilmiştir."
    )

    imp_df = artifacts["importance_df"]

    imp_col1, imp_col2 = st.columns([1, 1.5])
    with imp_col1:
        st.markdown("**Sıralı Özellik Önemi Tablosu**")
        st.dataframe(
            imp_df.style.format({"Önem Skoru": "{:.4f}"}),
            width="stretch",
        )
    with imp_col2:
        fig_imp, ax_imp = plt.subplots(figsize=(7, 4.2))
        sns.barplot(
            data=imp_df,
            x="Önem Skoru",
            y="Özellik",
            palette="viridis",
            ax=ax_imp,
        )
        ax_imp.set_title("Random Forest Özellik Önemi Sıralaması (Eğitim Seti)")
        ax_imp.set_xlabel("Önem Skoru")
        ax_imp.set_ylabel("Özellik")
        st.pyplot(fig_imp)
        plt.close(fig_imp)

    st.subheader("Sıralama Yorumu")
    st.write(
        "Tablo ve grafik incelendiğinde sınıflandırmaya en yüksek katkıyı "
        f"**{imp_df.loc[0, 'Özellik']}** ({imp_df.loc[0, 'Önem Skoru']:.3f}), "
        f"**{imp_df.loc[1, 'Özellik']}** ({imp_df.loc[1, 'Önem Skoru']:.3f}) ve "
        f"**{imp_df.loc[2, 'Özellik']}** ({imp_df.loc[2, 'Önem Skoru']:.3f}) "
        "özelliklerinin sağladığı görülür. Bu sonuç Sekme 2'deki grafiklerle de "
        "uyumludur: Cammeo ve Osmancik çeşitleri temel olarak tanenin uzunluğu, çevresi "
        "ve alanı bakımından ayrışmaktadır. Buna karşılık `Extent` ve `Minor_Axis_Length` "
        "iki sınıf arasında daha çok örtüştüğü için en düşük önem skorlarına sahiptir. "
        "Veri seti zaten yalnızca 7 özellikten oluştuğu için tüm özellikler modelde tutulmuştur."
    )

# ---------------------------------------------------------------
# SEKME 5 - Sınıflandırma Modeli
# ---------------------------------------------------------------
with tab5:
    st.header("Sınıflandırma Modeli")

    model_col, perf_col = st.columns([2, 1])

    with model_col:
        st.subheader("Model Kurulumu ve Veri Sızıntısız Pipeline")
        st.markdown(
            """
- **Veri Bölme:** Veri seti `%80 eğitim` (3.048 tane) ve `%20 test` (762 tane) olarak
  `stratify=y` ve `random_state=42` ile bölünmüştür.
- **Algoritma Seçimi:** **k-Nearest Neighbors (`KNeighborsClassifier(n_neighbors=5)`)**
  seçilmiştir. Tüm yordayıcı değişkenler sürekli sayısal şekil ölçümleri olduğu için
  benzer şekle sahip pirinç taneleri özellik uzayında birbirine yakın konumlanır.
- **Veri Sızıntısı Önleme:** Sekme 3'teki ölçek kontrolü kararı doğrultusunda
  `StandardScaler()` ve `KNeighborsClassifier` bir `scikit-learn Pipeline` içine
  alınmıştır. Böylece ölçekleyici **yalnızca eğitim setinden** öğrenir ve test seti
  ile kullanıcı girdilerine aynı dönüşüm uygulanır.
"""
        )

        st.subheader("Test Seti Karışıklık Matrisi (Confusion Matrix)")
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4))
        sns.heatmap(
            artifacts["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=artifacts["classes"],
            yticklabels=artifacts["classes"],
            ax=ax_cm,
        )
        ax_cm.set_title("Test Seti Karışıklık Matrisi")
        ax_cm.set_xlabel("Tahmin Edilen Sınıf")
        ax_cm.set_ylabel("Gerçek Sınıf")
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with perf_col:
        st.subheader("Model Performansı (Test Seti)")
        st.metric("Doğruluk (Accuracy)", f"%{artifacts['accuracy'] * 100:.2f}")
        st.metric("Hata Oranı (Error Rate)", f"%{artifacts['error_rate'] * 100:.2f}")
        st.caption(
            f"Test setindeki {len(artifacts['y_test'])} pirinç tanesi üzerinde "
            "ölçülmüştür."
        )

# ---------------------------------------------------------------
# SEKME 6 - Tahmin Yap
# ---------------------------------------------------------------
with tab6:
    st.header("Yeni Bir Pirinç Tanesi İçin Tahmin Yap")

    pred_col, info_col = st.columns([2, 1])

    with info_col:
        st.subheader("Model Güvenirliği")
        st.metric("Test Doğruluğu (Accuracy)", f"%{artifacts['accuracy'] * 100:.2f}")
        st.metric("Test Hata Oranı (Error Rate)", f"%{artifacts['error_rate'] * 100:.2f}")
        st.info(
            "Girdiğiniz değerler, eğitim setinden öğrenilen `StandardScaler` ile "
            "otomatik olarak ölçeklenip kNN modeline iletilir."
        )

    with pred_col:
        with st.form("prediction_form"):
            st.write("Pirinç tanesinin şekil ölçümlerini girin:")
            c1, c2 = st.columns(2)
            user_inputs = {}
            medians = df[FEATURES].median()
            mins = df[FEATURES].min()
            maxs = df[FEATURES].max()

            for i, feat in enumerate(FEATURES):
                target_col = c1 if i % 2 == 0 else c2
                step_val = 0.01 if maxs[feat] <= 1.0 else 1.0
                fmt = "%.4f" if maxs[feat] <= 1.0 else "%.2f"
                with target_col:
                    user_inputs[feat] = st.number_input(
                        feat,
                        min_value=float(mins[feat] * 0.5),
                        max_value=float(maxs[feat] * 1.5),
                        value=float(medians[feat]),
                        step=step_val,
                        format=fmt,
                    )

            submitted = st.form_submit_button("Tahmin Et", type="primary")

        if submitted:
            input_df = pd.DataFrame([user_inputs])
            pred_class = artifacts["model"].predict(input_df)[0]
            probs = artifacts["model"].predict_proba(input_df)[0]

            st.success(f"Tahmin Edilen Pirinç Çeşidi: **{pred_class}**")
            prob_df = pd.DataFrame(
                {
                    "Pirinç Çeşidi": artifacts["classes"],
                    "Olasılık": [f"%{p * 100:.1f}" for p in probs],
                }
            )
            st.table(prob_df)
