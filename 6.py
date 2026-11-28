# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from google.colab import files


# 2. Upload the CSV file
uploaded = files.upload()

# Get the uploaded filename
filename = list(uploaded.keys())[0]


# 3. Load the Dataset
dataset = pd.read_csv(filename)

print("First 5 Rows:")
print(dataset.head())


# 4. Statistical Description
print("\nDataset Description:")
print(dataset.describe())


# 5. Separate Input and Output
X = dataset[
    [
        'Area',
        'Bedrooms',
        'Age',
        'Distance'
    ]
]

y = dataset['House_Price']


# 6. Split Dataset into Training and Testing
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0
)


# 7. Create and Train Linear Regression Model
from sklearn.linear_model import LinearRegression

regressor = LinearRegression()

regressor.fit(X_train, y_train)


# 8. Display the Coefficients
coeff_df = pd.DataFrame(
    regressor.coef_,
    X.columns,
    columns=['Coefficient']
)

print("\nRegression Coefficients:")
print(coeff_df)


# 9. Make Predictions
y_pred = regressor.predict(X_test)

df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred
})

print("\nActual vs Predicted House Prices:")
print(df)


# 10. Model Evaluation
from sklearn import metrics

print(
    '\nMean Absolute Error:',
    metrics.mean_absolute_error(y_test, y_pred)
)

print(
    'Mean Squared Error:',
    metrics.mean_squared_error(y_test, y_pred)
)

print(
    'Root Mean Squared Error:',
    np.sqrt(metrics.mean_squared_error(y_test, y_pred))
)
