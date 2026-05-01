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

#predictor Variables
ingredient_predictors = concrete_data[
    [
        "Cement",
        "Slag",
        "Fly ash",
        "Water",
        "SP",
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

with open("regression_summary.txt", "w") as file:
    file.write(strength_model.summary().as_text())
#======================================================
## Save Predicted Values and Residuals

# Predicted strength values from the regression model
concrete_data["Predicted_Strength"] = strength_model.fittedvalues
# Residuals = actual strength - predicted strength
concrete_data["Residuals"] = strength_model.resid
# Save a new CSV with the original data plus predictions and residuals
concrete_data.to_csv("concrete_sample_100_with_results.csv", index=False)

# ============================================================
# Diagnostic Plot: Residuals vs Fitted Values
# ============================================================

plt.figure()
plt.scatter(concrete_data["Predicted_Strength"], concrete_data["Residuals"])
plt.axhline(y=0, linestyle="--")
plt.xlabel("Predicted Strength")
plt.ylabel("Residuals")
plt.title("Residuals vs Fitted Values")
plt.tight_layout()
plt.savefig("initial_residuals_vs_fitted.png", dpi=300)
plt.show()

# ============================================================
# Diagnostic Plot: Histogram of Residuals
# ============================================================

plt.figure()
plt.hist(concrete_data["Residuals"], bins=10)
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.title("Histogram of Residuals")
plt.tight_layout()
plt.savefig("initial_histogram_residuals.png", dpi=300)
plt.show()

# ============================================================
# Diagnostic Plot: Q-Q Plot of Residuals
# ============================================================

plt.figure()
stats.probplot(concrete_data["Residuals"], dist="norm", plot=plt)
plt.title("Q-Q Plot of Residuals")
plt.tight_layout()
plt.savefig("initial_qq_plot_residuals.png", dpi=300)
plt.show()

# ============================================================
# Diagnostic Plot: Actual vs Predicted Strength
# ============================================================

plt.figure()
plt.scatter(concrete_data["Compressive Strength (28-day)(Mpa)"], concrete_data["Predicted_Strength"])
plt.xlabel("Actual Strength")
plt.ylabel("Predicted Strength")
plt.title("Actual vs Predicted Strength")
plt.tight_layout()
plt.savefig("initial_actual_vs_predicted.png", dpi=300)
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

vif_table.to_csv("initial_vif_table.csv", index=False)

# ============================================================
# End of Analysis
# ============================================================

print("\nAnalysis complete. Files created:")
print("- regression_summary.txt")
print("- concrete_sample_100_with_results.csv")
print("- residuals_vs_fitted.png")
print("- histogram_residuals.png")
print("- qq_plot_residuals.png")
print("- actual_vs_predicted.png")
print("- vif_table.csv")