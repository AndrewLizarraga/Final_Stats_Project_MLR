# ============================================================
# Multiple Linear Regression Analysis
# Dataset: Concrete Strength / Slump dataset
#=======================================================
import pandas as pd # for reading csv file and stores it as a DataFram
import statsmodels.api as sm # used to build the MLR model, gives detailed regression summary with key values
import matplotlib.pyplot as plt
from scipy import stats 

from statsmodels.stats.outliers_influence import variance_inflation_factor

## Load the Data
concrete_data = pd.read_csv("concrete_sample_100.csv")

print("\nColumn names in dataset:")
print(concrete_data.columns)

#Response Variable
strength_response = concrete_data["Compressive Strength (28-day)(Mpa)"]

#predictor Variables -- removed SP
ingredient_predictors = concrete_data[
    [
        "Cement",
        "Slag",
        "Fly ash",
        "Water",
        "Coarse Aggr.",
        "Fine Aggr."
    ]
]

ingredient_predictors_with_intercept = sm.add_constant(ingredient_predictors)

#Fit the Multiple Linear Regression Model

strength_model = sm.OLS(
    strength_response,
    ingredient_predictors_with_intercept
).fit()

print("\nMultiple Linear Regression Output:")
print(strength_model.summary())

with open("refined1_regression_summary.txt", "w") as file:
    file.write(strength_model.summary().as_text())
#======================================================
## Save Predicted Values and Residuals

# Predicted strength values from the regression model
concrete_data["Predicted_Strength"] = strength_model.fittedvalues
# Residuals = actual strength - predicted strength
concrete_data["Residuals"] = strength_model.resid
# Save a new CSV with the original data plus predictions and residuals
concrete_data.to_csv("refined1_model_results.csv", index=False)

# ============================================================
# Diagnostic Plot: Residuals vs Fitted Values
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    concrete_data["Predicted_Strength"],
    concrete_data["Residuals"],
    alpha=0.75,
    edgecolors="black",
    linewidths=0.5
)

plt.axhline(y=0, linestyle="--", linewidth=1.5)

plt.xlabel("Predicted Strength (MPa)", fontsize=11)
plt.ylabel("Residuals", fontsize=11)
plt.title("Residuals vs Fitted Values", fontsize=14, fontweight="bold")

plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("refined1_residuals_vs_fitted.png", dpi=300)
plt.show()

# ============================================================
# Diagnostic Plot: Histogram of Residuals
# ============================================================

plt.figure(figsize=(8, 6))

plt.hist(
    concrete_data["Residuals"],
    bins=12,
    edgecolor="black",
    alpha=0.75,
    density=True
)

# Add a normal curve over the histogram
residual_mean = concrete_data["Residuals"].mean()
residual_std = concrete_data["Residuals"].std()

x_values = sorted(concrete_data["Residuals"])
normal_curve = stats.norm.pdf(x_values, residual_mean, residual_std)

plt.plot(x_values, normal_curve, linewidth=2)

plt.xlabel("Residuals", fontsize=11)
plt.ylabel("Density", fontsize=11)
plt.title("Histogram of Residuals with Normal Curve", fontsize=14, fontweight="bold")

plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("refined1_histogram_residuals.png", dpi=300)
plt.show()

# ============================================================
# Diagnostic Plot: Q-Q Plot of Residuals
# ============================================================

plt.figure(figsize=(8, 6))

stats.probplot(concrete_data["Residuals"], dist="norm", plot=plt)

plt.title("Q-Q Plot of Residuals", fontsize=14, fontweight="bold")
plt.xlabel("Theoretical Quantiles", fontsize=11)
plt.ylabel("Ordered Residuals", fontsize=11)

plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("refined1_qq_plot_residuals.png", dpi=300)
plt.show()


# ============================================================
# Diagnostic Plot: Actual vs Predicted Strength
# ============================================================

plt.figure(figsize=(8, 6))

actual_strength = concrete_data["Compressive Strength (28-day)(Mpa)"]
predicted_strength = concrete_data["Predicted_Strength"]

plt.scatter(
    actual_strength,
    predicted_strength,
    alpha=0.75,
    edgecolors="black",
    linewidths=0.5
)

# Add perfect prediction reference line
min_strength = min(actual_strength.min(), predicted_strength.min())
max_strength = max(actual_strength.max(), predicted_strength.max())

plt.plot(
    [min_strength, max_strength],
    [min_strength, max_strength],
    linestyle="--",
    linewidth=1.5
)

plt.xlabel("Actual Strength (MPa)", fontsize=11)
plt.ylabel("Predicted Strength (MPa)", fontsize=11)
plt.title("Actual vs Predicted Strength", fontsize=14, fontweight="bold")

plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("refined1_actual_vs_predicted.png", dpi=300)
plt.show()
plt.show()

# ============================================================
# Check Multicollinearity Using VIF
# ============================================================

vif_table = pd.DataFrame()

vif_table["Variable"] = ingredient_predictors_with_intercept.columns

vif_table["VIF"] = [
    variance_inflation_factor(ingredient_predictors_with_intercept.values, index)
    for index in range(ingredient_predictors_with_intercept.shape[1])
]

print("\nVIF Table:")
print(vif_table)

vif_table.to_csv("refined1_vif_table.csv", index=False)

# ============================================================
# End of Analysis
# ============================================================

print("\nAnalysis complete. Files created:")
print("- refined1_regression_summary.txt")
print("- refined1_model_results.csv")
print("- refined1_residuals_vs_fitted.png")
print("- refined1_histogram_residuals.png")
print("- refined1_qq_plot_residuals.png")
print("- refined1_actual_vs_predicted.png")
print("- refined1_vif_table.csv")