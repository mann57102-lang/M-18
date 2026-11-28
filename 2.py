# Import required libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Import file upload tool for Google Colab
from google.colab import files


# --------------------------------------------------
# 1. Upload the Iris CSV file
# --------------------------------------------------

uploaded_files = files.upload()

# Get the uploaded file name
file_name = list(uploaded_files.keys())[0]


# --------------------------------------------------
# 2. Load the dataset
# --------------------------------------------------

Iris = pd.read_csv(file_name)


# --------------------------------------------------
# 3. Display the first few rows
# --------------------------------------------------

Iris.head()


# --------------------------------------------------
# 4. Check the column names
# --------------------------------------------------

Iris.columns


# --------------------------------------------------
# 5. Check the shape of the dataset
# --------------------------------------------------

Iris.shape


# --------------------------------------------------
# 6. Check for missing values
# --------------------------------------------------

Iris.isnull().sum()


# --------------------------------------------------
# 7. Visualize missing values using a heatmap
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.heatmap(Iris.isnull(), cmap="spring")

plt.show()


# --------------------------------------------------
# 8. Drop the Id column
# --------------------------------------------------
# Id is an identifier and is not useful for
# statistical analysis or machine learning.

Iris.drop("Id", axis=1, inplace=True)


# Display the dataset after dropping Id
Iris.head()


# --------------------------------------------------
# 9. Remove rows containing missing values
# --------------------------------------------------

Iris.dropna(inplace=True)


# --------------------------------------------------
# 10. Check for missing values again
# --------------------------------------------------

Iris.isnull().sum()


# --------------------------------------------------
# 11. Visualize missing values after cleaning
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.heatmap(Iris.isnull(), cbar=False)

plt.show()


# --------------------------------------------------
# 12. Convert Species into dummy variables
# --------------------------------------------------

pd.get_dummies(Iris["Species"]).head()


# --------------------------------------------------
# 13. Create the Species dummy variables
# --------------------------------------------------

species = pd.get_dummies(
    Iris["Species"],
    drop_first=True
)

species.head(4)


# --------------------------------------------------
# 14. Check the Species categories
# --------------------------------------------------

Iris["Species"].value_counts()


# --------------------------------------------------
# 15. Create Species dummy variables
# --------------------------------------------------

species = pd.get_dummies(
    Iris["Species"],
    drop_first=True
)

species.head(4)


# --------------------------------------------------
# 16. Create Sepal Length categories
# --------------------------------------------------
# Convert numerical SepalLengthCm values into
# categorical groups before creating dummy variables.

sepal_length = pd.cut(
    Iris["SepalLengthCm"],
    bins=3,
    labels=["Short", "Medium", "Long"]
)

sepal_length.head(4)


# --------------------------------------------------
# 17. Create dummy variables for Sepal Length
# --------------------------------------------------

sepal_length = pd.get_dummies(
    sepal_length,
    drop_first=True
)

sepal_length.head(4)


# --------------------------------------------------
# 18. Combine the new dummy variables
#     with the original dataset
# --------------------------------------------------

Iris = pd.concat(
    [Iris, species, sepal_length],
    axis=1
)


# --------------------------------------------------
# 19. Display the final updated dataset
# --------------------------------------------------

Iris.head()
