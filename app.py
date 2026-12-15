import matplotlib.pyplot as plt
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
# Page configuration
# ---------------------------------------------------------------
st.set_page_config(page_title="Rice Variety Classification", layout="wide")


# Cache the dataset so the app stays fast
@st.cache_data
def load_data():
    return pd.read_csv("data/rice.csv")


df = load_data()
TARGET = "Class"
FEATURES = [c for c in df.columns if c != TARGET]


@st.cache_resource
def train_model_and_artifacts(data: pd.DataFrame):
    """Split data into train/test, compute feature importance, and fit kNN pipeline."""
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Random Forest feature importance on the training set only (no data leakage)
    rf_selector = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_selector.fit(X_train, y_train)
    importance_df = (
        pd.DataFrame(
            {"Feature": FEATURES, "Importance": rf_selector.feature_importances_}
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    # Leakage-free kNN Pipeline for Tab 5 and Tab 6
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

st.title("🌾 Rice Variety Classification App")
st.caption("Programming for Data Science – Term Project")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1 - Data Overview",
        "2 - Data Visualization",
        "3 - Data Pre-processing",
        "4 - Feature Importance",
        "5 - Classification Model",
        "6 - Make a Prediction",
    ]
)

# ---------------------------------------------------------------
# TAB 1 - Data Overview
# ---------------------------------------------------------------
with tab1:
    st.header("Data Overview")

    st.subheader("Dataset and Problem")
    st.markdown(
        """
**Dataset:** Rice (Cammeo and Osmancik)  
**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik)
(Cinar, I. & Koklu, M., 2019, Selcuk University). License: CC BY 4.0.

**Problem:** Can we predict whether a rice grain belongs to the **Cammeo** or
**Osmancik** variety based on its image-measured morphological (shape) features?

**Why it matters today:** Rice is a staple food for billions of people worldwide,
and certified varieties such as Cammeo and Osmancik are widely cultivated in Turkey.
Distinguishing varieties accurately is essential for quality control, seed purity,
and pricing in food processing. An automated classifier using simple shape
measurements offers producers and mills a fast, low-cost quality inspection tool.
"""
    )

    st.subheader("Rows, Target, and Predictive Variables")
    st.markdown(
        f"""
- **Each row** represents a single rice grain (measured from an image).
- **Target variable:** `{TARGET}` (rice variety: Cammeo / Osmancik).
- **Predictive variables:** {len(FEATURES)} numeric shape attributes.
"""
    )

    descriptions = pd.DataFrame(
        {
            "Variable": [
                "Area",
                "Perimeter",
                "Major_Axis_Length",
                "Minor_Axis_Length",
                "Eccentricity",
                "Convex_Area",
                "Extent",
            ],
            "Description": [
                "Number of pixels within the boundaries of the rice grain",
                "Perimeter of the rice grain",
                "Length of the longest line that can be drawn across the grain",
                "Length of the shortest line that can be drawn across the grain",
                "Measure of how round vs. elongated the grain is",
                "Number of pixels in the smallest convex hull enclosing the grain",
                "Ratio of the grain area to the bounding rectangle area",
            ],
        }
    )
    st.table(descriptions)

    st.subheader("Data Preview")
    st.dataframe(df.head(20), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Number of rows", df.shape[0])
    with col2:
        st.metric("Number of columns", df.shape[1])

    st.subheader("Data Types")
    st.dataframe(df.dtypes.astype(str).rename("Data type").to_frame())

    st.subheader("Summary Statistics (describe)")
    st.dataframe(df.describe().T, width="stretch")

    st.subheader("Missing Value Check")
    total_missing = int(df.isna().sum().sum())
    if total_missing == 0:
        st.success("There are no missing values in the dataset.")
    else:
        st.warning(f"There are {total_missing} missing values.")
        st.dataframe(df.isna().sum().rename("Missing count").to_frame())

    st.subheader("Target Class Distribution")
    counts = df[TARGET].value_counts()
    percentages = (counts / len(df) * 100).round(1)

    col_a, col_b = st.columns(2)
    with col_a:
        st.dataframe(
            pd.DataFrame({"Grain count": counts, "Percentage (%)": percentages})
        )
    with col_b:
        st.bar_chart(counts)

    largest = counts.idxmax()
    smallest = counts.idxmin()
    st.write(
        f"The majority class is **{largest}** ({counts.max()} grains, "
        f"{percentages.max()}%), while **{smallest}** has {counts.min()} grains "
        f"({percentages.min()}%). Although not perfectly balanced, the difference "
        "is moderate and does not pose a severe class imbalance problem."
    )

# ---------------------------------------------------------------
# TAB 2 - Data Visualization
# ---------------------------------------------------------------
with tab2:
    st.header("Data Visualization")
    st.write(
        "This section explores how the two rice varieties (**Cammeo** and "
        "**Osmancik**) differ across morphological features using three chart types."
    )

    # 1) Scatter Plot
    st.subheader("1. Scatter Plot")
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        x_var = st.selectbox("X-axis variable:", FEATURES, index=2, key="scatter_x")
    with sc_col2:
        y_var = st.selectbox("Y-axis variable:", FEATURES, index=3, key="scatter_y")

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
        ax1.set_title(f"{x_var} vs. {y_var} by Class")
        ax1.set_xlabel(x_var)
        ax1.set_ylabel(y_var)
        st.pyplot(fig1)
        plt.close(fig1)
    with text_col1:
        st.markdown("**Interpretation**")
        st.write(
            f"This scatter plot shows the relationship between **{x_var}** and "
            f"**{y_var}** coloured by rice variety. By default (`Major_Axis_Length` "
            "vs. `Minor_Axis_Length`), **Cammeo** grains clearly cluster at higher "
            "major-axis lengths, whereas **Osmancik** grains tend to be shorter. "
            "There is a visible separation boundary with a modest overlap region, "
            "showing that combining multiple shape features helps classification."
        )

    st.divider()

    # 2) Box Plot
    st.subheader("2. Box Plot")
    box_var = st.selectbox(
        "Variable to compare across classes:",
        FEATURES,
        index=0,
        key="box_var",
    )

    chart_col2, text_col2 = st.columns([2, 1])
    with chart_col2:
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        sns.boxplot(
            data=df,
            x=TARGET,
            y=box_var,
            hue=TARGET,
            palette="Set2",
            legend=False,
            ax=ax2,
        )
        ax2.set_title(f"{box_var} Distribution Across Classes")
        ax2.set_xlabel("Rice Variety (Class)")
        ax2.set_ylabel(box_var)
        st.pyplot(fig2)
        plt.close(fig2)
    with text_col2:
        st.markdown("**Interpretation**")
        st.write(
            f"This box plot compares the median, interquartile range, and outliers "
            f"of **{box_var}** between Cammeo and Osmancik. For size-related attributes "
            "like `Area`, **Cammeo** has a noticeably higher median than **Osmancik**. "
            "Only a small number of outliers appear at the extremes, so this feature "
            "provides strong discriminatory power for the classifier."
        )

    st.divider()

    # 3) Histogram
    st.subheader("3. Histogram")
    hist_var = st.selectbox(
        "Variable to plot:", FEATURES, index=4, key="hist_var"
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
        ax3.set_title(f"Distribution of {hist_var} by Class")
        ax3.set_xlabel(hist_var)
        ax3.set_ylabel("Count")
        st.pyplot(fig3)
        plt.close(fig3)
    with text_col3:
        st.markdown("**Interpretation**")
        st.write(
            f"This histogram displays the frequency distribution of **{hist_var}** "
            "for each variety. For `Eccentricity`, **Cammeo** shifts toward higher "
            "values (more elongated grains), while **Osmancik** tends toward lower "
            "values (rounder grains). Although single-variable distributions overlap "
            "partially, combining them enables high-accuracy classification."
        )

# ---------------------------------------------------------------
# TAB 3 - Data Pre-processing
# ---------------------------------------------------------------
with tab3:
    st.header("Data Pre-processing")

    st.subheader("1. Missing Value Check")
    st.success(
        "The dataset contains **0 missing values**, so no imputation step is required."
    )

    st.subheader("2. Correlation Analysis (Heatmap)")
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
        ax_corr.set_title("Correlation Heatmap of Numeric Features")
        st.pyplot(fig_corr)
        plt.close(fig_corr)
    with corr_col2:
        st.markdown("**Correlation Interpretation**")
        st.write(
            "The heatmap reveals strong positive correlations among size-based "
            "attributes: `Area` and `Convex_Area` (**0.999**), `Area` and "
            "`Perimeter` (**0.97**), and `Area` and `Major_Axis_Length` (**0.90**). "
            "In contrast, `Extent` is nearly uncorrelated with size features "
            "(around -0.06). This indicates that size variables carry overlapping "
            "geometric information."
        )

    st.divider()

    st.subheader("3. Scale Check & Standardization")
    st.write(
        "Inspecting the value ranges shows vastly different scales: `Area` spans "
        "**7,551 – 18,913** and `Convex_Area` spans **7,723 – 19,099**, whereas "
        "`Eccentricity` spans **0.78 – 0.95** and `Extent` spans **0.50 – 0.86**."
    )

    # Before / After demonstration for exploration
    scaler_demo = StandardScaler()
    df_scaled_demo = pd.DataFrame(
        scaler_demo.fit_transform(df[FEATURES]), columns=FEATURES
    )

    before_stats = df[FEATURES].agg(["min", "mean", "std", "max"]).T.round(3)
    after_stats = df_scaled_demo.agg(["min", "mean", "std", "max"]).T.round(3)

    b_col, a_col = st.columns(2)
    with b_col:
        st.markdown("**Before Scaling (Raw Values)**")
        st.dataframe(before_stats, width="stretch")
    with a_col:
        st.markdown("**After Scaling (Z-score Standardization)**")
        st.dataframe(after_stats, width="stretch")

    st.markdown("**Scale Check Decision**")
    st.info(
        "**Decision: Standardization (Z-score) IS NEEDED.**\n\n"
        "In Tab 5 we use **k-Nearest Neighbors (kNN)**, which is a distance-based "
        "algorithm. Without scaling, `Area` and `Convex_Area` (in the thousands) "
        "would dominate Euclidean distances while `Eccentricity` and `Extent` "
        "(between 0 and 1) would have virtually no impact. Standardization puts "
        "all features on a common scale (mean 0, standard deviation 1)."
    )

    st.warning(
        "**Data Leakage Note:** The table above demonstrates scaling on the full "
        "dataset for exploratory visualization only. In Tab 5, `StandardScaler` "
        "is placed inside a `scikit-learn Pipeline` so it is fitted **only on "
        "the training set (`X_train`)** and applied unchanged to `X_test` and Tab 6 inputs."
    )

# ---------------------------------------------------------------
# TAB 4 - Feature Importance
# ---------------------------------------------------------------
with tab4:
    st.header("Feature Importance & Selection")
    st.write(
        "To identify which shape attributes contribute most to the classification "
        "decision, **Random Forest Feature Importance (`feature_importances_`)** "
        "was computed **on the training set (`X_train`, 80%) only**. This method "
        "is well-suited for continuous numeric predictors and captures non-linear "
        "relationships."
    )

    imp_df = artifacts["importance_df"]

    imp_col1, imp_col2 = st.columns([1, 1.5])
    with imp_col1:
        st.markdown("**Sorted Feature Importance Table**")
        st.dataframe(
            imp_df.style.format({"Importance": "{:.4f}"}),
            width="stretch",
        )
    with imp_col2:
        fig_imp, ax_imp = plt.subplots(figsize=(7, 4.2))
        sns.barplot(
            data=imp_df,
            x="Importance",
            y="Feature",
            hue="Feature",
            palette="viridis",
            legend=False,
            ax=ax_imp,
        )
        ax_imp.set_title("Random Forest Feature Importance (Training Set)")
        ax_imp.set_xlabel("Importance Score")
        ax_imp.set_ylabel("Feature")
        st.pyplot(fig_imp)
        plt.close(fig_imp)

    st.subheader("Interpretation of the Ranking")
    st.write(
        "The top contributors are "
        f"**{imp_df.loc[0, 'Feature']}** ({imp_df.loc[0, 'Importance']:.3f}), "
        f"**{imp_df.loc[1, 'Feature']}** ({imp_df.loc[1, 'Importance']:.3f}), and "
        f"**{imp_df.loc[2, 'Feature']}** ({imp_df.loc[2, 'Importance']:.3f}). "
        "This aligns with the charts in Tab 2: Cammeo and Osmancik grains differ "
        "most in grain length, perimeter, and overall area. Meanwhile, `Extent` and "
        "`Minor_Axis_Length` have the lowest scores because their distributions "
        "overlap more heavily between the two classes. Since the dataset has only "
        "7 compact features, all 7 are retained for modeling."
    )

# ---------------------------------------------------------------
# TAB 5 - Classification Model
# ---------------------------------------------------------------
with tab5:
    st.header("Classification Model")

    model_col, perf_col = st.columns([2, 1])

    with model_col:
        st.subheader("Model Setup & Leakage-Free Pipeline")
        st.markdown(
            """
- **Train/Test Split:** The dataset is split into **80% training** (3,048 grains)
  and **20% test** (762 grains) using `stratify=y` and `random_state=42`.
- **Algorithm Choice:** **k-Nearest Neighbors (`KNeighborsClassifier(n_neighbors=5)`)**
  was chosen because all 7 predictors are continuous geometric measurements, so
  grains of the same variety lie close together in feature space.
- **No Data Leakage:** Following our Tab 3 scale check decision, `StandardScaler()`
  and `KNeighborsClassifier` are combined in a `scikit-learn Pipeline`. The scaler
  learns mean and standard deviation **from the training set only**, then transforms
  the test set and user inputs identically.
"""
        )

        st.subheader("Test Set Confusion Matrix")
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
        ax_cm.set_title("Test Set Confusion Matrix")
        ax_cm.set_xlabel("Predicted Class")
        ax_cm.set_ylabel("True Class")
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with perf_col:
        st.subheader("Model Performance (Test Set)")
        st.metric("Accuracy", f"{artifacts['accuracy'] * 100:.2f}%")
        st.metric("Error Rate", f"{artifacts['error_rate'] * 100:.2f}%")
        st.caption(
            f"Evaluated on {len(artifacts['y_test'])} unseen rice grains in the test set."
        )

# ---------------------------------------------------------------
# TAB 6 - Make a Prediction
# ---------------------------------------------------------------
with tab6:
    st.header("Make a Prediction")

    pred_col, info_col = st.columns([2, 1])

    with info_col:
        st.subheader("Model Reliability")
        st.metric("Test Accuracy", f"{artifacts['accuracy'] * 100:.2f}%")
        st.metric("Test Error Rate", f"{artifacts['error_rate'] * 100:.2f}%")
        st.info(
            "Your input values are scaled using the exact `StandardScaler` fitted "
            "on the training set before being passed to the kNN classifier."
        )

    with pred_col:
        with st.form("prediction_form"):
            st.write("Enter the shape measurements of a rice grain:")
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

            submitted = st.form_submit_button("Predict", type="primary")

        if submitted:
            input_df = pd.DataFrame([user_inputs])
            pred_class = artifacts["model"].predict(input_df)[0]
            probs = artifacts["model"].predict_proba(input_df)[0]

            st.success(f"Predicted Rice Variety: **{pred_class}**")
            prob_df = pd.DataFrame(
                {
                    "Rice Variety": artifacts["classes"],
                    "Probability": [f"{p * 100:.1f}%" for p in probs],
                }
            )
            st.table(prob_df)
