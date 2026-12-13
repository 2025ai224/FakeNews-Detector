import pandas as pd
from text_cleaning import clean_text

# Load the original dataset (it is NOT modified)
df = pd.read_csv("data/processed/news.csv")
print("Rows before cleaning:", len(df))

# Clean title and text
clean_df = df.copy()
clean_df["title"] = clean_df["title"].apply(clean_text)
clean_df["text"] = clean_df["text"].apply(clean_text)

# Drop articles with no text left (almost all were fake, so "empty = fake" is a shortcut)
empty = clean_df["text"] == ""
print("Dropped empty-text rows:", empty.sum())
clean_df = clean_df[~empty].reset_index(drop=True)
print("Rows after cleaning:", len(clean_df))

print("\nClass counts after cleaning (0=real, 1=fake):")
print(clean_df["label"].value_counts().sort_index())

# Check: did the fingerprints disappear?
real = clean_df[clean_df["label"] == 0]
fake = clean_df[clean_df["label"] == 1]

print("\nREAL articles still containing 'reuters':",
      real["text"].str.contains("reuters", case=False).sum())
print("FAKE articles still containing 'featured image':",
      fake["text"].str.contains("featured image", case=False).sum())
print("ALL articles still containing 'getty images':",
      clean_df["text"].str.contains("getty images", case=False).sum())

# Save as a NEW file
clean_df.to_csv("data/processed/news_clean.csv", index=False)
print("\nSaved: data/processed/news_clean.csv")