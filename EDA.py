# Import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the Iris dataset from a CSV string (assuming the data is saved as 'iris.csv')
# If your data is in a file, use: df = pd.read_csv('iris.csv')
data = """Id,SepalLengthCm,SepalWidthCm,PetalLengthCm,PetalWidthCm,Species
1,5.1,3.5,1.4,0.2,Iris-setosa
2,4.9,3.0,1.4,0.2,Iris-setosa
3,4.7,3.2,1.3,0.2,Iris-setosa
4,4.6,3.1,1.5,0.2,Iris-setosa
5,5.0,3.6,1.4,0.2,Iris-setosa
6,5.4,3.9,1.7,0.4,Iris-setosa
7,4.6,3.4,1.4,0.3,Iris-setosa
8,5.0,3.4,1.5,0.2,Iris-setosa
9,4.4,2.9,1.4,0.2,Iris-setosa
10,4.9,3.1,1.5,0.1,Iris-setosa
# ... include all rows here ...
150,5.9,3.0,5.1,1.8,Iris-virginica"""

from io import StringIO
df = pd.read_csv(StringIO(data))

# Display first 5 rows to inspect
print("First 5 rows of dataset:")
print(df.head())

# Basic info and descriptive statistics
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Check class distribution
print("\nSpecies counts:")
print(df['Species'].value_counts())

# Visualization

# 1. Pairplot showing feature relationships and class distinction
sns.pairplot(df, hue='Species', markers=["o", "s", "D"])
plt.suptitle("Iris Dataset Pairplot by Species", y=1.02)
plt.show()

# 2. Boxplots for each feature grouped by species
features = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
plt.figure(figsize=(12, 8))
for i, feature in enumerate(features, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(x='Species', y=feature, data=df)
    plt.title(f"Boxplot of {feature} by Species")
plt.tight_layout()
plt.show()

# 3. Histogram distributions of features
df[features].hist(edgecolor='black', figsize=(10, 8))
plt.suptitle("Feature Distributions")
plt.show()

# 4. Correlation heatmap between features
plt.figure(figsize=(8, 6))
sns.heatmap(df[features].corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()
