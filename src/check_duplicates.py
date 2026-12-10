import pandas as pd
from pathlib import Path

data_path = Path("data/raw")

fake = pd.read_csv(data_path / "Fake.csv")
real = pd.read_csv(data_path / "True.csv")

# Normalize title and article text
def normalize(df):
    df = df.copy()

    for col in ["title", "text"]:
        df[col] = (
            df[col].fillna("")
            .astype(str)
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    return df

fake = normalize(fake)
real = normalize(real)

# Find articles appearing in both datasets
fake_articles = set(zip(fake["title"], fake["text"]))
real_articles = set(zip(real["title"], real["text"]))

common_articles = fake_articles.intersection(real_articles)

print("Articles appearing in both datasets:", len(common_articles))