# -----------------------------
# 1. Import Libraries
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine

# -----------------------------
# 2. Load the Dataset
# -----------------------------
wine_data = load_wine()
df = pd.DataFrame(wine_data.data, columns=wine_data.feature_names)
df['target'] = wine_data.target  # Add target column

# -----------------------------
# 3. Basic Info
# -----------------------------
print("\nFirst 5 rows:")
print(df.head())

print("\nShape of dataset:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())

# -----------------------------
# 4. Summary Statistics
# -----------------------------
print("\nStatistical Summary:\n", df.describe())

# -----------------------------
# 5. Target Class Distribution
# -----------------------------
plt.figure(figsize=(5,4))
sns.countplot(x='target', data=df, palette='Set2')
plt.title("Target Class Distribution")
plt.show()

# -----------------------------
# 6. Feature Distributions
# -----------------------------
df.drop('target', axis=1).hist(figsize=(15,10), bins=15, edgecolor='black')
plt.suptitle("Feature Distributions", y=1.02)
plt.show()

# -----------------------------
# 7. Correlation Heatmap
# -----------------------------
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=False, cmap='coolwarm', linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.show()

# -----------------------------
# 8. Pairplot for First Few Features
# -----------------------------
sns.pairplot(df[['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'target']], hue='target', palette='Set1')
plt.suptitle("Pairplot of Selected Features", y=1.02)
plt.show()
