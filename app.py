import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("Advertising.csv")

# Show first 5 rows
print("First 5 Rows of Dataset:")
print(data.head())

# Features (input)
X = data[['TV', 'Radio', 'Newspaper']]

# Target (output)
y = data['Sales']

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy score
score = r2_score(y_test, predictions)

print("\nSales Prediction Model Accuracy (R2 Score):", score)

# Compare actual vs predicted
results = pd.DataFrame({
    'Actual Sales': y_test,
    'Predicted Sales': predictions
})

print("\nActual vs Predicted:")
print(results.head())

# Graph
plt.scatter(y_test, predictions)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Sales Prediction using Linear Regression")
plt.show()