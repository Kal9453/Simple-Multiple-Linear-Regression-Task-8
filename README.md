# 📈 Task 8: Simple & Multiple Linear Regression
### AI & ML Internship — EduTech Solutions

---

## 📌 Objective
Implement Simple Linear Regression (single feature) and Multiple Linear Regression (multiple features) to predict sales from advertising spend, evaluate with MSE/R², and visualize the regression line and residuals.

---

## 📂 Repository Structure
```
├── linear_regression.py     ← Main Python script
├── advertising.csv          ← Advertising dataset (200 records)
├── regression_analysis.png  ← 6-panel regression visualizations
├── model_comparison.png     ← Simple vs Multiple LR metrics comparison
├── Task-8-Documentation.pdf ← Full report with interview Q&A
└── README.md                ← This file
```

---

## 📊 Dataset — Advertising
- **200 records**, 3 features: `TV`, `radio`, `newspaper` (ad spend in $1000s)
- Target: `sales` (units sold, in 1000s)
- Correlation with sales: TV=0.796, radio=0.465, newspaper=-0.048

---

## 🔄 Steps Performed

### Step 1 — Features (X) and Target (y)
```python
X_simple   = df[['TV']]                          # Simple LR
X_multiple = df[['TV', 'radio', 'newspaper']]    # Multiple LR
y          = df['sales']
```

### Step 2 — Train-Test Split (80/20)
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
160 training samples, 40 test samples.

### Step 3 — Simple Linear Regression (TV → Sales)
```
sales = 11.8707 + 0.0453 × TV
```
- Intercept = 11.87 → predicted sales when TV spend = 0
- Coefficient = 0.0453 → each $1000 more TV spend increases sales by ~0.045 units

### Step 4 — Multiple Linear Regression (TV + radio + newspaper → Sales)
```
sales = 6.9020 + 0.0464×TV + 0.1716×radio + 0.0088×newspaper
```

### Step 5 — Model Evaluation

| Metric | Simple LR (TV only) | Multiple LR (all 3) |
|--------|---------------------|----------------------|
| MSE | 6.933 | 2.214 |
| RMSE | 2.633 | 1.488 |
| MAE | 2.163 | 1.260 |
| **R²** | **0.7234** | **0.9117** |
| Adjusted R² | 0.7161 | 0.9043 |

**Improvement: +18.8 percentage points in R²** by adding radio and newspaper.

### Step 6 — Multicollinearity Check (VIF)
All VIF values < 5 → no serious multicollinearity among TV, radio, newspaper.

---

## 📸 Visualizations
![Regression Analysis](regression_analysis.png)
![Model Comparison](model_comparison.png)

---

## 💡 Interview Q&A

**Assumptions of Linear Regression?**
1. Linearity — relationship between X and y is linear
2. Independence — observations are independent
3. Homoscedasticity — constant variance of residuals
4. Normality — residuals are normally distributed
5. No multicollinearity (for multiple regression)

**R² vs Adjusted R²?**
R² always increases (or stays same) when adding features, even useless ones. Adjusted R² penalizes for the number of predictors, only increasing if a new feature genuinely improves the model. Adjusted R² < R² always (for k>0).

**Cost function in Linear Regression?**
Mean Squared Error (MSE): `J(β) = (1/n) Σ(yᵢ - ŷᵢ)²`. Linear Regression finds coefficients that minimize this via Ordinary Least Squares (OLS) or Gradient Descent.

**Significance of intercept and coefficients?**
Intercept (β0) = predicted y when all X=0. Coefficients (β1, β2...) = the change in y for a one-unit increase in that feature, holding others constant. Sign indicates direction; magnitude indicates strength of effect.

**Handling multicollinearity?**
1. Check VIF (Variance Inflation Factor) — VIF>10 is problematic
2. Remove or combine correlated features
3. Use Ridge/Lasso regression (regularization)
4. Use PCA to create uncorrelated components
5. Increase sample size

---

## ▶️ How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python linear_regression.py
```

---
*EduTech Solutions — AI & ML Internship | Task 8*
