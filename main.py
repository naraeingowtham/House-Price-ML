import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

print("Starting House Price ML Program...")

# Create a slightly bigger dataset (offline)
data = {
    "area":  [800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200],
    "rooms": [2,   2,   3,    3,    3,    3,    4,    4,    5,    5,    5,    6,    6,    6,    7],
    "age":   [10,  12,  8,    6,    5,    4,    3,    2,    1,    1,    2,    3,    4,    5,    6],
    "price": [50,  55,  65,   70,   80,   90,  100,  110,  130,  150,  165,  180,  195,  210,  230]
}

df = pd.DataFrame(data)

X = df[["area", "rooms", "age"]]
y = df["price"]

print("Dataset created successfully!")
print(df.head())

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split (more test points for better graph)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.4, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

print("Model training completed!")

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n--- Model Performance ---")
print("MAE:", mae)
print("RMSE:", rmse)

# Visualization (All data - cleaner for report)
y_all_pred = model.predict(X_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(y, y_all_pred, alpha=0.7)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices (All Data)")

# Reference diagonal (perfect prediction)
min_val = min(y.min(), y_all_pred.min())
max_val = max(y.max(), y_all_pred.max())
plt.plot([min_val, max_val], [min_val, max_val])

plt.grid(True)
plt.show()

