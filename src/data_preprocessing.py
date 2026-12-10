
import pandas as pd
from pathlib import Path

# Dataset paths
data_path = Path("data/raw")
output_path = Path("data/processed")

# Load datasets
fake = pd.read_csv(data_path / "Fake.csv")
real = pd.read_csv(data_path / "True.csv")

# Remove duplicate rows
fake = fake.drop_duplicates().copy()
real = real.drop_duplicates().copy()

# Add labels
fake["label"] = 1
real["label"] = 0

# Combine datasets
df = pd.concat([fake, real], ignore_index=True)

# Save clean dataset
output_path.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path / "news.csv", index=False)

print("Dataset preparation completed!")
print("Final shape:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts())
