# ============================================================
# Task 8: Simple & Multiple Linear Regression
# AI & ML Internship – EduTech Solutions
# Dataset: Advertising Dataset
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

NAVY='#0D2B55'; ORANGE='#E87722'; GREEN='#27ae60'; RED='#e74c3c'; PURPLE='#8e44ad'

print("="*65)
print("  TASK 8: SIMPLE & MULTIPLE LINEAR REGRESSION")
print("  Dataset: Advertising Dataset")
print("="*65)

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD & SPLIT FEATURES/TARGET
# ─────────────────────────────────────────────────────────────
df = pd.read_csv('advertising.csv')
print(f"\nShape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nStatistics:\n{df.describe().round(2)}")
print(f"\nCorrelation with sales:\n{df.corr()['sales'].drop('sales').round(3).to_string()}")

# Features (X) and Target (y)
X_simple   = df[['TV']]                       # Simple LR: single feature
X_multiple = df[['TV', 'radio', 'newspaper']] # Multiple LR: all features
y          = df['sales']

print(f"\nFeatures (X) for Simple LR  : ['TV']")
print(f"Features (X) for Multiple LR: ['TV', 'radio', 'newspaper']")
print(f"Target   (y)                : 'sales'")

# ─────────────────────────────────────────────────────────────
# STEP 2 — TRAIN-TEST SPLIT (80/20)
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 2: TRAIN-TEST SPLIT (80/20)")
print("─"*65)

X_train_s, X_test_s, y_train, y_test = train_test_split(
    X_simple, y, test_size=0.2, random_state=42)

X_train_m, X_test_m, _, _ = train_test_split(
    X_multiple, y, test_size=0.2, random_state=42)

print(f"\nTraining set: {len(X_train_s)} samples ({len(X_train_s)/len(df)*100:.0f}%)")
print(f"Test set    : {len(X_test_s)} samples ({len(X_test_s)/len(df)*100:.0f}%)")

# ─────────────────────────────────────────────────────────────
# STEP 3 — SIMPLE LINEAR REGRESSION (TV → Sales)
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 3: SIMPLE LINEAR REGRESSION (TV → Sales)")
print("─"*65)

simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train)

print(f"\nModel: sales = {simple_model.intercept_:.4f} + {simple_model.coef_[0]:.4f} * TV")
print(f"  Intercept (b0) = {simple_model.intercept_:.4f}")
print(f"  Coefficient(b1)= {simple_model.coef_[0]:.4f}")
print(f"\nInterpretation: With $0 TV spend, predicted sales = {simple_model.intercept_:.2f} units.")
print(f"  Each additional $1000 in TV ad spend increases sales by ~{simple_model.coef_[0]:.4f} units.")

# Predict
y_pred_simple = simple_model.predict(X_test_s)

# ─────────────────────────────────────────────────────────────
# STEP 4 — MULTIPLE LINEAR REGRESSION (TV + radio + newspaper → Sales)
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 4: MULTIPLE LINEAR REGRESSION (TV + radio + newspaper → Sales)")
print("─"*65)

multiple_model = LinearRegression()
multiple_model.fit(X_train_m, y_train)

print(f"\nModel: sales = {multiple_model.intercept_:.4f}", end="")
for feat, coef in zip(X_multiple.columns, multiple_model.coef_):
    sign = '+' if coef >= 0 else '-'
    print(f" {sign} {abs(coef):.4f}*{feat}", end="")
print()

print(f"\n  Intercept (b0) = {multiple_model.intercept_:.4f}")
for feat, coef in zip(X_multiple.columns, multiple_model.coef_):
    print(f"  Coefficient {feat:>10s} = {coef:>8.4f}  "
          f"→ $1000 more {feat} spend changes sales by {coef:.4f} units")

y_pred_multiple = multiple_model.predict(X_test_m)

# ─────────────────────────────────────────────────────────────
# STEP 5 — EVALUATION (MSE & R²)
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 5: MODEL EVALUATION (MSE, RMSE, MAE, R²)")
print("─"*65)

def evaluate(y_true, y_pred, name, n_features):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    n    = len(y_true)
    adj_r2 = 1 - (1-r2)*(n-1)/(n-n_features-1)
    print(f"\n  {name}")
    print(f"    MSE          = {mse:.4f}")
    print(f"    RMSE         = {rmse:.4f}")
    print(f"    MAE          = {mae:.4f}")
    print(f"    R²           = {r2:.4f}")
    print(f"    Adjusted R²  = {adj_r2:.4f}")
    return {'mse':mse,'rmse':rmse,'mae':mae,'r2':r2,'adj_r2':adj_r2}

simple_metrics   = evaluate(y_test, y_pred_simple,   "Simple Linear Regression  (TV only)", 1)
multiple_metrics = evaluate(y_test, y_pred_multiple, "Multiple Linear Regression (TV+radio+newspaper)", 3)

print(f"""
  Comparison:
    Simple LR  R² = {simple_metrics['r2']:.4f}  →  TV alone explains {simple_metrics['r2']*100:.1f}% of sales variance
    Multiple LR R²= {multiple_metrics['r2']:.4f}  →  All 3 features explain {multiple_metrics['r2']*100:.1f}% of sales variance
    Improvement   = +{(multiple_metrics['r2']-simple_metrics['r2'])*100:.1f} percentage points
""")

# ─────────────────────────────────────────────────────────────
# STEP 6 — MULTICOLLINEARITY CHECK (VIF)
# ─────────────────────────────────────────────────────────────
print("─"*65)
print("STEP 6: MULTICOLLINEARITY CHECK (VIF)")
print("─"*65)

vif_data = pd.DataFrame()
vif_data['feature'] = X_multiple.columns
vifs = []
for col in X_multiple.columns:
    others = [c for c in X_multiple.columns if c != col]
    r2_aux = LinearRegression().fit(X_multiple[others], X_multiple[col]).score(X_multiple[others], X_multiple[col])
    vif = 1 / (1 - r2_aux) if r2_aux < 1 else np.inf
    vifs.append(vif)
vif_data['VIF'] = vifs
print(f"\n{vif_data.to_string(index=False)}")
print("\n  Rule of thumb: VIF > 10 indicates serious multicollinearity. All features OK here.")

# ─────────────────────────────────────────────────────────────
# STEP 7 — VISUALIZATIONS
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 7: VISUALIZATIONS")
print("─"*65)

fig = plt.figure(figsize=(20, 14))
fig.suptitle("Task 8 — Simple & Multiple Linear Regression\nAdvertising Dataset",
             fontsize=15, fontweight='bold')

# ── 1. Regression line: Simple LR ──
ax1 = fig.add_subplot(2, 3, 1)
ax1.scatter(X_train_s, y_train, alpha=0.5, color=NAVY, label='Training data', s=30)
ax1.scatter(X_test_s, y_test, alpha=0.7, color=ORANGE, label='Test data', s=35, marker='s')
x_line = np.linspace(X_simple['TV'].min(), X_simple['TV'].max(), 100).reshape(-1,1)
y_line = simple_model.predict(x_line)
ax1.plot(x_line, y_line, color=RED, lw=2.5,
         label=f'y = {simple_model.intercept_:.2f} + {simple_model.coef_[0]:.4f}x')
ax1.set_xlabel("TV Advertising Spend ($1000s)")
ax1.set_ylabel("Sales (units, 1000s)")
ax1.set_title("Simple Linear Regression\nRegression Line: TV → Sales", fontweight='bold')
ax1.legend(fontsize=9)

# ── 2. Actual vs Predicted (Simple) ──
ax2 = fig.add_subplot(2, 3, 2)
ax2.scatter(y_test, y_pred_simple, alpha=0.7, color=NAVY, s=40, edgecolors='white')
lims = [min(y_test.min(), y_pred_simple.min()), max(y_test.max(), y_pred_simple.max())]
ax2.plot(lims, lims, color=RED, lw=2, ls='--', label='Perfect Prediction')
ax2.set_xlabel("Actual Sales"); ax2.set_ylabel("Predicted Sales")
ax2.set_title(f"Simple LR: Actual vs Predicted\nR² = {simple_metrics['r2']:.3f}", fontweight='bold')
ax2.legend(fontsize=9)

# ── 3. Residual plot (Simple) ──
ax3 = fig.add_subplot(2, 3, 3)
residuals_simple = y_test - y_pred_simple
ax3.scatter(y_pred_simple, residuals_simple, alpha=0.7, color=PURPLE, s=40, edgecolors='white')
ax3.axhline(y=0, color=RED, lw=2, ls='--')
ax3.set_xlabel("Predicted Sales"); ax3.set_ylabel("Residuals (Actual - Predicted)")
ax3.set_title(f"Simple LR: Residual Plot\nMSE = {simple_metrics['mse']:.3f}", fontweight='bold')

# ── 4. Actual vs Predicted (Multiple) ──
ax4 = fig.add_subplot(2, 3, 4)
ax4.scatter(y_test, y_pred_multiple, alpha=0.7, color=GREEN, s=40, edgecolors='white')
lims2 = [min(y_test.min(), y_pred_multiple.min()), max(y_test.max(), y_pred_multiple.max())]
ax4.plot(lims2, lims2, color=RED, lw=2, ls='--', label='Perfect Prediction')
ax4.set_xlabel("Actual Sales"); ax4.set_ylabel("Predicted Sales")
ax4.set_title(f"Multiple LR: Actual vs Predicted\nR² = {multiple_metrics['r2']:.3f}", fontweight='bold')
ax4.legend(fontsize=9)

# ── 5. Residual plot (Multiple) ──
ax5 = fig.add_subplot(2, 3, 5)
residuals_multiple = y_test - y_pred_multiple
ax5.scatter(y_pred_multiple, residuals_multiple, alpha=0.7, color='#16a085', s=40, edgecolors='white')
ax5.axhline(y=0, color=RED, lw=2, ls='--')
ax5.set_xlabel("Predicted Sales"); ax5.set_ylabel("Residuals")
ax5.set_title(f"Multiple LR: Residual Plot\nMSE = {multiple_metrics['mse']:.3f}", fontweight='bold')

# ── 6. Feature coefficients (Multiple) ──
ax6 = fig.add_subplot(2, 3, 6)
coef_df = pd.DataFrame({'feature': X_multiple.columns, 'coefficient': multiple_model.coef_})
colors_bar = [GREEN if c > 0 else RED for c in coef_df['coefficient']]
bars = ax6.bar(coef_df['feature'], coef_df['coefficient'], color=colors_bar, edgecolor='white')
ax6.axhline(y=0, color='black', lw=0.8)
ax6.set_title("Multiple LR: Feature Coefficients\n(Effect of $1000 spend on sales units)", fontweight='bold')
ax6.set_ylabel("Coefficient")
for b, c in zip(bars, coef_df['coefficient']):
    ax6.text(b.get_x()+b.get_width()/2, b.get_height()+(0.002 if c>0 else -0.006),
             f'{c:.4f}', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('regression_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: regression_analysis.png")

# ── Comparison bar chart ──
fig2, ax = plt.subplots(figsize=(10, 6))
metrics_names = ['MSE','RMSE','MAE','R²']
simple_vals   = [simple_metrics['mse'], simple_metrics['rmse'], simple_metrics['mae'], simple_metrics['r2']]
multiple_vals = [multiple_metrics['mse'], multiple_metrics['rmse'], multiple_metrics['mae'], multiple_metrics['r2']]
x = np.arange(len(metrics_names)); w=0.35
b1 = ax.bar(x-w/2, simple_vals,  w, label='Simple LR (TV only)', color=NAVY, edgecolor='white')
b2 = ax.bar(x+w/2, multiple_vals,w, label='Multiple LR (TV+radio+newspaper)', color=ORANGE, edgecolor='white')
ax.set_xticks(x); ax.set_xticklabels(metrics_names)
ax.set_title("Model Comparison: Simple vs Multiple Linear Regression", fontweight='bold', fontsize=13)
ax.legend()
ax.bar_label(b1, fmt='%.3f', fontsize=9)
ax.bar_label(b2, fmt='%.3f', fontsize=9)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: model_comparison.png")

# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
print(f"""
{'='*65}
FINAL SUMMARY
{'='*65}
Dataset : Advertising (200 records, 3 features → sales)

SIMPLE LINEAR REGRESSION (TV → Sales)
  Equation : sales = {simple_model.intercept_:.4f} + {simple_model.coef_[0]:.4f} * TV
  R²       : {simple_metrics['r2']:.4f}
  MSE      : {simple_metrics['mse']:.4f}
  RMSE     : {simple_metrics['rmse']:.4f}

MULTIPLE LINEAR REGRESSION (TV + radio + newspaper → Sales)
  Equation : sales = {multiple_model.intercept_:.4f} + {multiple_model.coef_[0]:.4f}*TV + {multiple_model.coef_[1]:.4f}*radio + {multiple_model.coef_[2]:.4f}*newspaper
  R²       : {multiple_metrics['r2']:.4f}
  Adj. R²  : {multiple_metrics['adj_r2']:.4f}
  MSE      : {multiple_metrics['mse']:.4f}
  RMSE     : {multiple_metrics['rmse']:.4f}

Key Takeaway: Adding radio and newspaper spend improves R² from
{simple_metrics['r2']:.3f} to {multiple_metrics['r2']:.3f} — radio has meaningful
predictive power; newspaper has minimal impact (near-zero coefficient).
{'='*65}
✅ Task 8 Complete!
""")
