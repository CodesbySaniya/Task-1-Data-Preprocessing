import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/Titanic-Dataset.csv")

print("Dataset Shape:", df.shape)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column
df.drop("Cabin", axis=1, inplace=True)

# Encode categorical variables
le = LabelEncoder()

df["Sex"] = le.fit_transform(df["Sex"])
df["Embarked"] = le.fit_transform(df["Embarked"])

# Standardization
scaler = StandardScaler()
df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])

# Boxplot for outlier detection
plt.figure(figsize=(8,5))
sns.boxplot(x=df["Fare"])
plt.title("Outlier Detection using Boxplot")
plt.savefig("screenshots/boxplot.png")
plt.show()

# Save cleaned data
df.to_csv("data/cleaned_titanic.csv", index=False)

print("\nPreprocessing Completed Successfully!")
