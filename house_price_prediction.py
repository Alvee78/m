# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2. Load dataset
data = pd.read_csv("train.csv")

# 3. Select features and target
X = data[['GrLivArea']]
y = data['SalePrice']

# 4. Handle missing values
X = X.fillna(X.mean())

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Create Linear Regression model
model = LinearRegression()

# 7. Train the model
model.fit(X_train, y_train)

# 8. Predict house prices
y_pred = model.predict(X_test)

# 9. Evaluate model
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation")
print("-----------------------")
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)

# 10. Predict a new house price
new_house = pd.DataFrame({
    'GrLivArea': [2000]
})

predicted_price = model.predict(new_house)

print("\nPredicted House Price:", predicted_price[0])

# 11. Visualize actual vs predicted prices
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")

plt.show()

# 12. Visualize regression line (area vs price)
# 12. Visualize regression line (area vs price)

# Sort by living area
sorted_indices = np.argsort(X_test['GrLivArea'])

X_sorted = X_test['GrLivArea'].iloc[sorted_indices]
y_actual_sorted = y_test.iloc[sorted_indices]
y_pred_sorted = y_pred[sorted_indices]

plt.figure(figsize=(8, 5))

# Actual values
plt.scatter(X_sorted, y_actual_sorted, label='Actual')

# Predicted regression line
plt.plot(X_sorted, y_pred_sorted,
         color='red', label='Predicted', alpha=0.8)

plt.xlabel("Living Area (sq ft)")
plt.ylabel("House Price")
plt.title("House Price Prediction")
plt.legend()
plt.grid()
plt.show()
