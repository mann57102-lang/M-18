# 1. Import Libraries
import matplotlib.pyplot as plt
import numpy as np
from sklearn import linear_model

# Importing libraries for model evaluation
from sklearn.metrics import mean_squared_error, r2_score


# 2. Create Dataset
house_area = np.array([
    500, 600, 700, 800, 900,
    1000, 1100, 1200, 1300, 1400
])

house_price = np.array([
    15, 18, 21, 24, 27,
    30, 33, 36, 39, 42
])


# 3. Use only one feature
house_area = house_area[:, np.newaxis]


# 4. Split the data into training/testing sets
house_area_train = house_area[:-2]
house_area_test = house_area[-2:]


# 5. Split the targets into training/testing sets
house_price_train = house_price[:-2]
house_price_test = house_price[-2:]


# 6. Create Linear Regression object
model = linear_model.LinearRegression()


# 7. Train the model using the training sets
model.fit(house_area_train, house_price_train)


# 8. Make predictions using the testing set
house_price_pred = model.predict(house_area_test)


# 9. Model Evaluation

# The coefficients
print("Coefficient:", model.coef_)

# The intercept
print("Intercept:", model.intercept_)

# The mean squared error
print(
    "Mean squared error: %.2f"
    % mean_squared_error(house_price_test, house_price_pred)
)

# The coefficient of determination
print(
    "Coefficient of determination: %.2f"
    % r2_score(house_price_test, house_price_pred)
)


# 10. Predict the price of a new house
new_house = np.array([[1500]])

predicted_price = model.predict(new_house)

print("Predicted House Price:", predicted_price[0], "Lakhs")


# 11. Plot outputs
plt.scatter(
    house_area_test,
    house_price_test,
    color="black",
    label="Actual Price"
)

plt.plot(
    house_area_test,
    house_price_pred,
    color="blue",
    linewidth=3,
    label="Predicted Price"
)

plt.xlabel("House Area (sq. ft.)")
plt.ylabel("House Price (Lakhs)")
plt.title("House Price Prediction using Linear Regression")

plt.legend()
plt.grid(True)

plt.show()
