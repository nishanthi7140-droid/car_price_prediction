import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset (IMPORTANT FIX)
df = pd.read_csv("car_data.csv")

# Clean column names
df.columns = df.columns.str.strip()

print("Columns:", df.columns)

# Convert categorical data
df = pd.get_dummies(df, drop_first=True)

# Split data
X = df.drop("selling_price", axis=1)
y = df["selling_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("\nPredictions:", y_pred)