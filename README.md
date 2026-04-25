# 🐧 Penguin Body Mass Predictor (CMP310)

This project was developed for **CMP310 – Fundamentals of Machine Learning Assessment**.  
The aim is to predict a penguin’s **body mass (g)** using features from the Modified Palmer Penguins dataset.

---

## 📊 Overview

This project follows a typical machine learning pipeline:

- Data Loading
- Exploratory Data Analysis (EDA)
- Data Cleaning
- Preprocessing
- Model Training (Random Forest)
- Evaluation & Visualisation
- Demo Predictions (Holdout Samples)

---

## 🔍 Exploratory Data Analysis (EDA)

EDA was performed to understand the dataset and identify patterns:

- Checked data types and missing values
- Analysed distributions of categorical features (Island, Sex, Clutch Completion)
- Identified relationships between features

### Correlation Heatmap
![Correlation Heatmap](Diagrams/corr_heatmap.png)

### Culmen Length vs Body Mass
![Scatter Plot](Diagrams/scatter_plot.png)

---

## 🧹 Data Cleaning

- Removed columns with no useful information:
  - `Region`, `Stage` (constant values)
  - `studyName`, `Individual ID`, `Date Egg`, `Comments`
- Fixed invalid values (e.g. `"."` in `Sex` column)

---

## ⚙️ Preprocessing

- Missing values handled:
  - Numerical → mean
  - Categorical → mode
- Categorical data encoded using `LabelEncoder`
- Features scaled to 0–1 range using `MinMaxScaler`

---

## 🤖 Model

A **Random Forest Regressor** was used with **GridSearchCV** to optimise performance.

### Tuned Parameters:
- `n_estimators`
- `max_depth`

---

## 📈 Evaluation Metrics

Model performance was evaluated using:

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score

---

## 📉 Results

### Actual vs Predicted
![Predicted vs Actual](Diagrams/predicted_vs_actual.png)

### Residual Plot
![Residual Plot](Diagrams/residuals.png)

---

## 🧪 Demo (Holdout Samples)

- 3 samples were removed before training
- Used to simulate real-world predictions

### Example Output:
- Sample 1 → Actual: 4493g | Predicted: 4465g | Error: 0.6%
- Sample 2 → Actual: 5587g | Predicted: 5663g | Error: 1.3%
- Sample 3 → Actual: 5000g | Predicted: 4920g | Error: 1.6%
- Sample 4 → Actual: 4508g | Predicted: 4411g | Error: 2.1%

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python penguin_body_mass.py
```
---
## 👤 Author
**Jayden Robertson**
