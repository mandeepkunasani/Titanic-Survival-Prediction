import pandas as pd

# Load cleaned dataset
df = pd.read_csv("cleaned_titanic.csv")

print("===== Basic Statistics =====")
print(df.describe())

print("\n===== Survival Count =====")
print(df["Survived"].value_counts())

print("\n===== Gender vs Survival =====")
print(pd.crosstab(df["Sex"], df["Survived"]))

print("\n===== Passenger Class vs Survival =====")
print(pd.crosstab(df["Pclass"], df["Survived"]))

print("\n===== Average Age =====")
print(df["Age"].mean())

print("\n===== Average Fare =====")
print(df["Fare"].mean())