import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
file_path = r"D:\DigitalFraudDetection\data\processed\creditcard_cleaned.csv"
df = pd.read_csv(file_path)

os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

# Graph 1: Fraud vs Genuine
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Class",
    hue="Class",
    palette={0: "green", 1: "red"},
    legend=False
)

plt.yscale("log")
plt.title("Fraud vs Genuine Transactions")
plt.xlabel("0 = Genuine | 1 = Fraud")
plt.ylabel("Number of Transactions (Log Scale)")
plt.savefig("outputs/transaction_distribution.png")
plt.show()

# Graph 2: Transaction Amount Distribution
df["LogAmount"] = np.log1p(df["Amount"])

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="LogAmount",
    hue="Class",
    bins=50,
    stat="density",
    common_norm=False
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Log Transaction Amount")
plt.ylabel("Density")
plt.savefig("outputs/amount_distribution.png")
plt.show()

print("Both visualizations completed!")
print("Graphs saved in outputs folder.")