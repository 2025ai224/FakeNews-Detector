
import pandas as pd

# Load the prepared dataset
df = pd.read_csv("data/processed/news.csv")

print("DATASET SHAPE:")
print(df.shape)

print("\nCLASS DISTRIBUTION:")
print(df["label"].value_counts())

print("\nCLASS DISTRIBUTION (%):")
print((df["label"].value_counts(normalize=True) * 100).round(2))

print("\nNEWS SUBJECTS:")
print(df["subject"].value_counts())

print("\nMISSING VALUES:")
print(df.isnull().sum())
# Calculate title and article lengths
df["title_length"] = df["title"].str.split().str.len()
df["text_length"] = df["text"].str.split().str.len()

print("\nAVERAGE TITLE LENGTH:")
print(df["title_length"].mean().round(2), "words")

print("\nAVERAGE ARTICLE LENGTH:")
print(df["text_length"].mean().round(2), "words")

print("\nAVERAGE LENGTH BY CLASS:")
print(df.groupby("label")[["title_length", "text_length"]].mean().round(2))
import matplotlib.pyplot as plt

# Create output folder
from pathlib import Path
Path("reports/figures").mkdir(parents=True, exist_ok=True)

# Graph 1: Class distribution
df["label"].value_counts().sort_index().plot(
    kind="bar",
    title="Fake vs Real News Distribution"
)

plt.xticks([0, 1], ["Fake", "Real"], rotation=0)
plt.ylabel("Number of Articles")
plt.tight_layout()
plt.savefig("reports/figures/class_distribution.png")
plt.show()
plt.close()

# Graph 2: Average article length
df.groupby("label")["text_length"].mean().plot(
    kind="bar",
    title="Average Article Length by Class"
)

plt.xticks([0, 1], ["Real", "Fake"], rotation=0)
plt.ylabel("Average Words")
plt.tight_layout()
plt.savefig("reports/figures/article_length.png")
plt.show()
plt.close()