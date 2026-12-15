# Pirinç Çeşidi Sınıflandırma Uygulaması (Rice Classification App)

**Öğrenci Adı Soyadı:** Dilara Toraman  
**Öğrenci Numarası:** 0515220013  
**Ders:** Programming for Data Science (Term Project)  
**GitHub Deposu:** https://github.com/dilaratoraman/pds-streamlit-0515220013 *(kendi kullanıcı adınızla kontrol edin)*  
**Canlı Uygulama (Streamlit Community Cloud):** *(Deploy ettikten sonra `https://....streamlit.app` linkini buraya ekleyin)*

---

## Proje Hakkında
Bu Streamlit uygulaması, görüntü işleme ile ölçülmüş şekil özelliklerini kullanarak iki sertifikalı pirinç çeşidini (**Cammeo** ve **Osmancik**) sınıflandıran uçtan uca bir veri bilimi iş akışı sunar:
1. **Veriye Genel Bakış:** Veri seti tanıtımı, değişken açıklamaları, eksik değer kontrolü ve sınıf dağılımı.
2. **Veri Görselleştirme:** Saçılım grafiği (scatter plot), kutu grafiği (box plot) ve histogram ile sınıf ayrımlarının yorumlanması.
3. **Veri Ön İşleme:** Korelasyon ısı haritası, Z-score standardizasyon öncesi/sonrası karşılaştırması ve ölçek kontrolü kararı.
4. **Özellik Önemi:** Eğitim seti üzerinde Random Forest özellik önemi sıralaması ve yorumu.
5. **Sınıflandırma Modeli:** Veri sızıntısı olmadan (`Pipeline`) eğitilmiş `StandardScaler + KNeighborsClassifier(n_neighbors=5)` modeli ve test seti doğruluk/hata oranı.
6. **Tahmin Yap:** Kullanıcının girdiği şekil ölçümlerine göre anlık sınıf ve olasılık tahmini.

---

## Veri Seti
- **Adı:** Rice (Cammeo and Osmancik)
- **Oluşturanlar:** İlker Çınar ve Murat Köklü (2019, Selçuk Üniversitesi)
- **Kaynak:** [UCI Machine Learning Repository — Rice (Cammeo and Osmancik)](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik)
- **Lisans:** CC BY 4.0
- **Boyut:** 3.810 satır, 7 sayısal yordayıcı değişken (`Area`, `Perimeter`, `Major_Axis_Length`, `Minor_Axis_Length`, `Eccentricity`, `Convex_Area`, `Extent`) ve 1 kategorik hedef değişken (`Class`).

---

## Yerel Ortamda Çalıştırma
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## References
- Cinar, I., & Koklu, M. (2019). Classification of Rice Varieties Using Artificial Intelligence Methods. *International Journal of Intelligent Systems and Applications in Engineering*, 7(3), 188–194.
- UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik
- Streamlit Documentation: https://docs.streamlit.io
- Scikit-learn Documentation (Pipeline, StandardScaler, KNeighborsClassifier, RandomForestClassifier): https://scikit-learn.org

---

## AI Use Statement
- **Kullanılan Araçlar:** Antigravity (Gemini) / Claude.
- **Kullanım Amacı:** Proje yapısı oluşturma, `app.py` sekmelerinin (görselleştirme, ön işleme, özellik önemi, leakage-free pipeline, tahmin arayüzü) kodlanması, hata giderme ve `README.md` dokümantasyonunun hazırlanması.
- **Doğrulama:** Üretilen kodlar yerel ortamda `streamlit run app.py` ile çalıştırılarak, tüm sekmelerin hatasız yüklendiği, veri sızıntısı olmadan `Pipeline` ile eğitim/test ayrımının yapıldığı ve tahmin formunun doğru sonuç ürettiği bizzat kontrol edilmiştir.
