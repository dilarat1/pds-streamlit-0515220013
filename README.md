# Rice Variety Classification App

**Student Name:** Dilara Toraman  
**Student Number:** 0515220013  
**Course:** Programming for Data Science (Term Project)  
**GitHub Repository:** https://github.com/dilarat1/pds-streamlit-0515220013  
**Live App (Streamlit Community Cloud):** https://pds-app-0515220013-49lsalrnkxumkcudmgxd5h.streamlit.app/

---

## Project Overview
This Streamlit web application walks through a complete, leakage-free classification workflow on the **Rice (Cammeo and Osmancik)** dataset:
1. **Data Overview:** Problem statement, real-world relevance, feature descriptions, missing value check, summary statistics, and class distribution.
2. **Data Visualization:** Interactive scatter plot, box plot, and histogram with interpretations beside each chart.
3. **Data Pre-processing:** Missing value verification, correlation heatmap, Z-score standardization before/after comparison, and scale check decision.
4. **Feature Importance:** Random Forest feature importance computed strictly on the training set, with sorted table, bar chart, and interpretation.
5. **Classification Model:** Leakage-free `Pipeline` (`StandardScaler` + `KNeighborsClassifier(n_neighbors=5)`) trained on 80% of the data and evaluated on the 20% test set, displaying accuracy, error rate, and confusion matrix.
6. **Make a Prediction:** Interactive form applying the same fitted `Pipeline` to user inputs, showing predicted class, class probabilities, and model reliability metrics.

---

## Dataset
- **Name:** Rice (Cammeo and Osmancik)
- **Creators:** Ilker Cinar & Murat Koklu (2019, Selcuk University)
- **Source:** [UCI Machine Learning Repository — Rice (Cammeo and Osmancik)](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik)
- **License:** CC BY 4.0
- **Size:** 3,810 rows, 7 numeric predictive features (`Area`, `Perimeter`, `Major_Axis_Length`, `Minor_Axis_Length`, `Eccentricity`, `Convex_Area`, `Extent`), and 1 categorical target (`Class`: Cammeo / Osmancik).

---

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## References
- Cinar, I., & Koklu, M. (2019). Classification of Rice Varieties Using Artificial Intelligence Methods. *International Journal of Intelligent Systems and Applications in Engineering*, 7(3), 188–194.
- UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik
- Streamlit Documentation: https://docs.streamlit.io
- Scikit-learn Documentation (`Pipeline`, `StandardScaler`, `KNeighborsClassifier`, `RandomForestClassifier`): https://scikit-learn.org

---

## AI Use Statement
- **Tools Used:** Antigravity (Gemini) / Claude.
- **How It Was Used:** Assisted with structuring the Streamlit tabs, implementing visualizations, leakage-free `Pipeline` modeling, prediction form, debugging, and drafting `README.md`.
- **Verification:** The generated code was run and tested locally (`streamlit run app.py` and `streamlit.testing.v1.AppTest`) to verify all six tabs render without errors, preprocessing is fitted only on the training set, and predictions match the trained pipeline.
