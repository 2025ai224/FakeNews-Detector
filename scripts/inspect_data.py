import pandas as pd
from pathlib import Path

# Dataset folder
data_path = Path("data/raw")

# Read both CSV files
fake = pd.read_csv(data_path / "Fake.csv")
real = pd.read_csv(data_path / "True.csv")

# Display dataset information
for name, df in [("Fake News", fake), ("Real News", real)]:

    print(f"\n{name}")
    print("-" * 40)

    print("Shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

# Total records
print("\nTotal records:", len(fake) + len(real))

# Class distribution
print("\nClass Distribution:")
print("Fake:", len(fake))
print("Real:", len(real))           


                                      


                                            