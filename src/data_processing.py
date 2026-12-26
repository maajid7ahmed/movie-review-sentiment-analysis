
# Movie Review Data Processing
# Cleans dataset/IMDB Dataset.csv into dataset/clean_movie_reviews.csv
# Run: python src/data_processing.py

import html
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "dataset" / "IMDB Dataset.csv"
CLEAN_PATH = ROOT / "dataset" / "clean_movie_reviews.csv"

# --------------------------------
# 1) Load + initial snapshot
# --------------------------------
df = pd.read_csv(RAW_PATH)

print("\n=== 1) INITIAL SNAPSHOT ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== LABEL VALUES ===")
print(df["sentiment"].value_counts(dropna=False))

# --------------------------------
# 2) Drop rows with missing text
# A review without text cannot be classified.
# --------------------------------
before = len(df)

df = df.dropna(subset=["review", "sentiment"]).copy()

print("\n=== 2) DROP MISSING VALUES ===")
print("Rows:", before, "->", len(df))

# Rename columns to match our NLP project format
df = df.rename(columns={
    "review": "text",
    "sentiment": "label"
})

# Convert columns to strings
df["text"] = df["text"].astype(str)
df["label"] = df["label"].astype(str)

# --------------------------------
# 3) Normalize the labels
# Remove spaces and convert labels to lowercase.
# --------------------------------
df["label"] = df["label"].str.strip().str.lower()

print("\n=== 3) NORMALIZE LABELS ===")
print(df["label"].value_counts())

# Keep only valid sentiment classes
before = len(df)

df = df[df["label"].isin(["positive", "negative"])].copy()

print("Invalid labels removed:", before - len(df))
print(df["label"].value_counts())

# --------------------------------
# 4) Decode HTML entities and remove HTML tags
# &amp; becomes &
# &lt; becomes <
# <br /> HTML tags are removed.
# --------------------------------
has_entities = df["text"].str.contains(
    r"&lt;|&gt;|&amp;|&quot;|&#",
    regex=True,
    na=False
)

print("\n=== 4) DECODE HTML ===")
print("Reviews with HTML entities:", has_entities.sum())

example_index = has_entities[has_entities].index[0] if has_entities.any() else None

if example_index is not None:
    print("Before:", df.loc[example_index, "text"][:300])

df["text"] = df["text"].apply(html.unescape)

# Remove HTML tags but preserve the words around them
df["text"] = df["text"].apply(
    lambda x: re.sub(r"<[^>]+>", " ", x)
)

if example_index is not None:
    print("After:", df.loc[example_index, "text"][:300])

# --------------------------------
# 5) Normalize whitespace
# Remove unnecessary spaces and newlines.
# --------------------------------
extra_spaces = (
    df["text"] != df["text"].str.split().str.join(" ")
).sum()

df["text"] = df["text"].str.split().str.join(" ")

print("\n=== 5) NORMALIZE WHITESPACE ===")
print("Reviews with extra spaces fixed:", extra_spaces)

# Remove reviews that became empty after cleaning
before = len(df)
df = df[df["text"].str.strip() != ""].copy()

print("Empty reviews removed:", before - len(df))

# --------------------------------
# 6) Remove duplicates
# Remove repeated reviews before train/test splitting.
# --------------------------------
before = len(df)

# Find reviews that have conflicting sentiment labels
conflicts = df.groupby("text")["label"].nunique()
conflicting_texts = conflicts[conflicts > 1].index

# Remove ambiguous duplicate reviews
df = df[~df["text"].isin(conflicting_texts)].copy()

print("\nConflicting reviews removed:", len(conflicting_texts))

# Remove remaining duplicate reviews
before_duplicates = len(df)
df = df.drop_duplicates(subset=["text"])

print("Duplicate reviews removed:", before_duplicates - len(df))

# --------------------------------
# 7) Final snapshot + save
# --------------------------------
print("\n=== 7) FINAL SNAPSHOT ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Missing labels:", df["label"].isna().sum())
print("Labels:", df["label"].value_counts().to_dict())

print(
    "Positive share:",
    round((df["label"] == "positive").mean() * 100, 1),
    "%"
)

print(
    "Negative share:",
    round((df["label"] == "negative").mean() * 100, 1),
    "%"
)

# Keep only the two columns required for sentiment analysis
df = df[["text", "label"]]

df.to_csv(CLEAN_PATH, index=False)

print("\nSaved:", CLEAN_PATH)
print("\n=== CLEAN DATA PREVIEW ===")
print(df.head())
