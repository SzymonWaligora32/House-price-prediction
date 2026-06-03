import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("train.csv")

print("Dataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nSalePrice Summary:")
print(df["SalePrice"].describe())

# Graph 1 - House Price Distribution
plt.figure(figsize=(8,5))
plt.hist(df["SalePrice"], bins=30)
plt.title("Distribution of House Prices")
plt.xlabel("Sale Price")
plt.ylabel("Number of Houses")
plt.show()

# Correlation analysis
numeric_df = df.select_dtypes(include=["int64", "float64"])

correlation = numeric_df.corr()["SalePrice"].sort_values(ascending=False)

print("\nTop 10 Variables Correlated with SalePrice:")
print(correlation.head(10))

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Select only numerical variables
numeric_df = df.select_dtypes(include=["int64", "float64"])

# Remove missing values
numeric_df = numeric_df.fillna(numeric_df.median())

# Features and target
X = numeric_df.drop("SalePrice", axis=1)
y = numeric_df["SalePrice"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nLinear Regression Results")
print("MAE:", round(mae, 2))
print("R²:", round(r2, 4))

from sklearn.tree import DecisionTreeRegressor

# Decision Tree
tree_model = DecisionTreeRegressor(random_state=42)

tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)

tree_mae = mean_absolute_error(y_test, tree_predictions)
tree_r2 = r2_score(y_test, tree_predictions)

print("\nDecision Tree Results")
print("MAE:", round(tree_mae, 2))
print("R²:", round(tree_r2, 4))

from sklearn.ensemble import RandomForestRegressor

# Random Forest
forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

forest_model.fit(X_train, y_train)

forest_predictions = forest_model.predict(X_test)

forest_mae = mean_absolute_error(y_test, forest_predictions)
forest_r2 = r2_score(y_test, forest_predictions)

print("\nRandom Forest Results")
print("MAE:", round(forest_mae, 2))
print("R²:", round(forest_r2, 4))

# Feature Importance
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": forest_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Most Important Features")
print(importance_df.head(10))