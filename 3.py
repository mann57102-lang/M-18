# 1. Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# 2. Create Dataset
data = {
    'Experience': [1, 5, 2, 8, 6, 3, 7, 4, 9, 2],
    'Working_Hours': [35, 45, 30, 50, 48, 38, 49, 40, 55, 32],
    'Salary': [
        'Low', 'High', 'Low', 'High', 'High',
        'Low', 'High', 'Low', 'High', 'Low'
    ]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)


# 3. Data Preprocessing
print("\nMissing Values:")
print(df.isnull().sum())

df = df.drop_duplicates()
df = df.dropna()

df['Salary'] = df['Salary'].map({
    'Low': 0,
    'High': 1
})

print("\nPreprocessed Dataset:")
print(df)


# 4. Separate Input and Output
X = df[['Experience', 'Working_Hours']]
y = df['Salary']


# 5. Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))


# 6. Create and Train Classification Model
model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)


# 7. Make Predictions
y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred)


# 8. Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# 9. Predict Salary for a New Employee
new_employee = pd.DataFrame({
    'Experience': [6],
    'Working_Hours': [42]
})

prediction = model.predict(new_employee)

if prediction[0] == 1:
    print("\nNew Employee Salary: HIGH")
else:
    print("\nNew Employee Salary: LOW")


# 10. Matplotlib Scatter Plot
high_salary = df[df['Salary'] == 1]
low_salary = df[df['Salary'] == 0]

plt.figure(figsize=(8, 5))

plt.scatter(
    high_salary['Experience'],
    high_salary['Working_Hours'],
    color='green',
    label='High Salary',
    marker='o',
    s=100
)

plt.scatter(
    low_salary['Experience'],
    low_salary['Working_Hours'],
    color='blue',
    label='Low Salary',
    marker='x',
    s=100
)

plt.xlabel("Experience (Years)")
plt.ylabel("Working Hours per Week")

plt.title("Employee Salary Classification")

plt.legend()
plt.grid(True)

plt.show()
