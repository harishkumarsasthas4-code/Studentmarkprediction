import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("dataset.csv")

# Input and output
X = data[['Hours']]
y = data['Marks']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
hours = float(input("Enter study hours: "))
prediction = model.predict([[hours]])

print(f"Predicted Marks: {prediction[0]:.2f}")

# Plot
plt.scatter(X, y)
plt.plot(X, model.predict(X), color='red')
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.show()
