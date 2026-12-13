import joblib
import numpy as np
import pandas as pd

# 1. Load data and the saved pipeline (nothing is modified)
df = pd.read_csv("data/processed/news.csv")
model = joblib.load("models/fake_news_pipeline.joblib")

# 2. How often does a source tag appear in each class?
first_part = df["text"].str[:120]
for label, name in [(0, "REAL"), (1, "FAKE")]:
    subset = first_part[df["label"] == label]
    pct = subset.str.contains("Reuters", case=False).mean() * 100
    print(f"{name}: 'Reuters' in first 120 characters -> {pct:.1f}% of articles")

fake_text = df.loc[df["label"] == 1, "text"]
print(f"FAKE: contains 'Featured image' -> "
      f"{fake_text.str.contains('Featured image', case=False).mean() * 100:.1f}%")

# 3. Which words does the model trust most?
names = model.named_steps["preprocessor"].get_feature_names_out()
coefs = model.named_steps["classifier"].coef_[0]
order = np.argsort(coefs)

print("\nTop 15 words pushing toward REAL (label 0):")
for i in order[:15]:
    print(f"  {names[i]:40s} {coefs[i]:.2f}")

print("\nTop 15 words pushing toward FAKE (label 1):")
for i in order[::-1][:15]:
    print(f"  {names[i]:40s} {coefs[i]:.2f}")