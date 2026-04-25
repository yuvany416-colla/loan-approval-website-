import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib

np.random.seed(42)
n = 1000

df = pd.DataFrame({
    "distance_from_home": np.random.randint(1, 2000, n),
    "distance_from_last_transaction": np.random.randint(1, 1000, n),
    "ratio_to_median_purchase_price": np.random.uniform(0.5, 5, n),
    "repeat_retailer": np.random.choice([0, 1], n, p=[0.4, 0.6]),
    "used_chip": np.random.choice([0, 1], n, p=[0.3, 0.7]),
    "used_pin_number": np.random.choice([0, 1], n, p=[0.2, 0.8]),
    "online_order": np.random.choice([0, 1], n, p=[0.5, 0.5]),
})

# Better fraud logic
df["fraud"] = (
    (df["distance_from_home"] > 1000) |
    (df["distance_from_last_transaction"] > 500) |
    (df["ratio_to_median_purchase_price"] > 3) |
    ((df["used_chip"] == 0) & (df["used_pin_number"] == 0) & (df["online_order"] == 1))
).astype(int)

X = df.drop("fraud", axis=1)
y = df["fraud"]

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

joblib.dump(model, "logistic_regression_model.pkl")

print("Fixed model saved!")