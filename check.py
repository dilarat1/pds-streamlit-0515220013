import pandas as pd

df = pd.read_csv("data/rice.csv")
print(df.shape)
print(df.dtypes)
print(df.isna().sum())
print(df["Class"].value_counts())
print(df.describe())
