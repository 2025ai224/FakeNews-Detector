import re
from pathlib import Path

import pandas as pd


# Words that reveal the website, not whether the news is true
SOURCE_TAGS = [
    r"^.{0,120}?\(reuters\)\s*-?\s*",                        # WASHINGTON (Reuters) -
    r"(featured image|image via|photo via).{0,80}$",         # photo credit at the end
    r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+",          # links
    r"reuters|getty images|featured image|21st century wire|21wire"
]


def clean_text(text):

    # Remove extra spaces and new lines
    text = " ".join(text.split())

    # Remove every source tag
    for tag in SOURCE_TAGS:
        text = re.sub(tag, " ", text, flags=re.IGNORECASE)

    return " ".join(text.split())


def transform_data():

    # Get the project folder
    project_folder = Path(__file__).resolve().parent.parent
    raw_folder = project_folder / "data" / "raw"
    processed_folder = project_folder / "data" / "processed"

    # Read both raw files
    fake_df = pd.read_csv(raw_folder / "Fake.csv")
    real_df = pd.read_csv(raw_folder / "True.csv")

    # Add the target: 0 = real, 1 = fake
    fake_df["label"] = 1
    real_df["label"] = 0

    # Put both files in one DataFrame
    news_df = pd.concat([fake_df, real_df], ignore_index=True)
    print(f"Raw articles: {len(news_df)}")

    # Clean the title and the text
    news_df["title"] = news_df["title"].apply(clean_text)
    news_df["text"] = news_df["text"].apply(clean_text)

    # Remove articles without text
    rows_before = len(news_df)
    news_df = news_df[news_df["text"] != ""]
    print(f"Empty articles removed: {rows_before - len(news_df)}")

    # Remove repeated articles, so the same article
    # cannot be in both the training and the test data
    rows_before = len(news_df)
    news_df = news_df.drop_duplicates(subset="text")
    print(f"Repeated articles removed: {rows_before - len(news_df)}")

    print(f"Final articles: {len(news_df)}")
    print(f"Real: {(news_df['label'] == 0).sum()}")
    print(f"Fake: {(news_df['label'] == 1).sum()}")

    # Save processed dataset
    processed_folder.mkdir(parents=True, exist_ok=True)
    output_file = processed_folder / "news.csv"
    news_df.to_csv(output_file, index=False)

    print(f"Processed dataset saved at: {output_file}")




if __name__ == "__main__":
    transform_data()
