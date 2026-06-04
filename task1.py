import pandas as pd

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)

print("===== First 5 Rows =====")
print(df.head())

print("\n===== Dataset Shape =====")
print(df.shape)

print("\n===== Column Names =====")
print(df.columns)

print("\n===== Data Types =====")
print(df.dtypes)

print("\n===== Dataset Info =====")
print(df.info())

print("\n===== Summary Statistics =====")
print(df.describe())