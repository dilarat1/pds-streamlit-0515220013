# Veriyi UCI'den bir kere indirip data/rice.csv olarak kaydeder.
# Veri seti: Rice (Cammeo and Osmancik), Cinar & Koklu (2019), UCI ML Repository
# https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik
from ucimlrepo import fetch_ucirepo

rice = fetch_ucirepo(id=545)
df = rice.data.features.copy()
df["Class"] = rice.data.targets["Class"]
df.to_csv("data/rice.csv", index=False)
print(df.shape)
