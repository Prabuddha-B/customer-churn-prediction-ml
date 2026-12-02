# Bank Customer Churn Prediction (XGBoost & Keras MLP)

&lt;a href=&quot;https://www.google.com/search?q=https://colab.research.google.com/github/Prabuddha-B/customer-churn-prediction-ml/blob/main/Notebook/customer\_churn\_prediction.ipynb&quot;&gt;&lt;img src=&quot;https://colab.research.google.com/assets/colab-badge.svg&quot; alt=&quot;Open In Colab&quot;/&gt;&lt;/a&gt;

An end-to-end machine learning pipeline predicting bank customer churn across **10,000 customer records** (`79.62%` retained vs. `20.38%` churned), comparing **XGBoost** and a **Keras Multilayer Perceptron (MLP)** with data leakage elimination, class-imbalance handling (`SMOTE` vs. `scale_pos_weight`), and `RandomizedSearchCV` hyperparameter optimization.

## Pipeline Architecture

```text
Raw Dataset (10,000 × 18)
      │
      ▼
Leakage & ID Removal (RowNumber, CustomerId, Surname, Complain)
      │
      ▼
Stratified 80:20 Split (8,000 Train / 2,000 Test)
      │
      ▼
ColumnTransformer (19 Features)
  ├── StandardScaler (10 numerical features)
  └── OneHotEncoder (Geography, Gender, Card Type)
      │
      ▼
Imbalance Handling & Model Training
  ├── XGBoost (scale_pos_weight=3.91 vs. SMOTE 6,370/class)
  └── Keras MLP (Dense 64 ReLU → Dense 1 Sigmoid, 1,345 params)
      │
      ▼
RandomizedSearchCV (cv=3, scoring="f1") ──► Tuned XGBoost (ROC-AUC: 0.8687, F1: 0.6319)
```

## Key Engineering Highlights

- **Data Leakage Elimination:** Exploratory `pd.crosstab` analysis revealed that the `Complain` feature had a `99.51%` churn correlation, acting as a post-hoc proxy rather than a pre-churn predictor. Dropping it prevented inflated, non-generalizable metrics.
- **Imbalance Strategy Comparison:** Evaluated `SMOTE` oversampling (`6,370` samples per class) against native class weighting (`scale_pos_weight = 3.91`). Class weighting outperformed SMOTE on both Recall (`0.6299` vs. `0.5196`) and F1-score (`0.5991` vs. `0.5761`).
- **Hyperparameter Optimization (`RandomizedSearchCV`):**
  - **Tuned XGBoost** (`n_estimators=100`, `max_depth=7`, `learning_rate=0.1`, `subsample=0.8`): Achieved **0.8687 ROC-AUC**, **0.6985 Recall**, and **0.6319 F1-score** (CV F1: `0.6066`).
  - **Tuned Keras MLP** (`hidden_units=64`, `lr=0.001`, `epochs=20`, `batch_size=16`): Achieved **0.8655 Accuracy**, **0.7623 Precision**, and **0.6003 F1-score** (CV F1: `0.5787`).

## Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost (Class-Weighted) | 0.8280 | 0.5711 | 0.6299 | 0.5991 |
| XGBoost + SMOTE | 0.8440 | 0.6463 | 0.5196 | 0.5761 |
| Keras MLP (Baseline) | **0.8655** | **0.7725** | 0.4828 | 0.5943 |
| **Tuned XGBoost (Best)** | 0.8340 | 0.5769 | **0.6985** | **0.6319** |
| Tuned Keras MLP | **0.8655** | 0.7623 | 0.4951 | 0.6003 |

> **Why Tuned XGBoost Won:** In customer retention, missing an at-risk customer (False Negative) is far costlier than a false alarm. Tuned XGBoost delivered the highest **Recall (`0.6985`)** and **F1-Score (`0.6319`)** with a **0.8687 ROC-AUC**.

## Visualizations & Key Drivers

Top predictive features from the Tuned XGBoost model: **`NumOfProducts`** (`0.2019`), **`IsActiveMember`** (`0.1192`), **`Age`** (`0.1120`), **`Geography_Germany`** (`0.0764`), and **`Balance`** (`0.0543`).

&lt;table&gt;
  &lt;tr&gt;
    &lt;td align=&quot;center&quot;&gt;&lt;b&gt;Model Performance Comparison&lt;/b&gt;&lt;/td&gt;
    &lt;td align=&quot;center&quot;&gt;&lt;b&gt;ROC Curve (Tuned XGBoost)&lt;/b&gt;&lt;/td&gt;
  &lt;/tr&gt;
  &lt;tr&gt;
    &lt;td&gt;&lt;img src=&quot;Outputs/Model%20Comparison%20Bar%20Chart.png&quot; alt=&quot;Model Comparison Bar Chart&quot; width=&quot;100%&quot;/&gt;&lt;/td&gt;
    &lt;td&gt;&lt;img src=&quot;Outputs/ROC%20Curve.png&quot; alt=&quot;ROC Curve - Tuned XGBoost&quot; width=&quot;100%&quot;/&gt;&lt;/td&gt;
  &lt;/tr&gt;
  &lt;tr&gt;
    &lt;td colspan=&quot;2&quot; align=&quot;center&quot;&gt;&lt;b&gt;Top 10 Most Important Features&lt;/b&gt;&lt;br/&gt;&lt;img src=&quot;Outputs/Feature%20Importance%20Plot.png&quot; alt=&quot;Feature Importance Plot&quot; width=&quot;70%&quot;/&gt;&lt;/td&gt;
  &lt;/tr&gt;
&lt;/table&gt;

## Repository Structure

- `Dataset/` — Bank Customer Churn dataset (`10,000` records, sourced from [Kaggle](https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn))
- `Notebook/customer_churn_prediction.ipynb` — Complete EDA, preprocessing, model training, HPO, and evaluation notebook
- `Outputs/` — Evaluation plots (`Model Comparison Bar Chart.png`, `ROC Curve.png`, `Feature Importance Plot.png`) and [Technical Report (PDF)](https://www.google.com/search?q=Outputs/ML_PA1_Report.pdf)

## Tech Stack

`Python` · `XGBoost` · `TensorFlow / Keras` · `SciKeras` · `Scikit-Learn` · `Imbalanced-Learn (SMOTE)` · `Pandas` · `Matplotlib`

## License

This project is licensed under the [MIT License](https://www.google.com/search?q=LICENSE).
