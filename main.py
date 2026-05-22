import pandas as pd

# Load dataset
df = pd.read_csv("IRIS.csv")

# Basic dataset information
print(df.head())
print(df.info())
print(df.isnull().sum())

# Select features and target
from sklearn.model_selection import train_test_split
X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
y = df["species"]

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create and train model
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier()
model.fit(x_train, y_train)

# Prediction
y_pred = model.predict(x_test)

print("Predictions:", y_pred)

# Accuracy
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

import matplotlib.pyplot as plt

# Create Figure
plt.figure(figsize=(8, 5))

# Actual Values
plt.scatter(
    range(len(y_test)),
    y_test,
    label="Actual",
    marker="o"
)

# Predicted Values
plt.scatter(
    range(len(y_pred)),
    y_pred,
    label="Predicted",
    marker="x"
)

# Graph Details
plt.title("Actual vs Predicted Iris Species")

plt.xlabel("Samples")

plt.ylabel("Species")

plt.legend()
plt.tight_layout()
plt.show()