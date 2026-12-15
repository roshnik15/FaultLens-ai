import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_MAP = {
    0: "Bug / Crash",
    1: "UX / Performance",
    2: "Praise / General",
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s\.\!\?\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def infer_label_from_row(row: pd.Series) -> int | None:
    if "label" in row and pd.notna(row["label"]):
        val = int(row["label"])
        if val in (0, 1, 2):
            return val

    if "category" in row and pd.notna(row["category"]):
        cat = str(row["category"]).strip().lower()
        if any(k in cat for k in ("bug", "crash", "error", "defect", "issue")):
            return 0
        if any(k in cat for k in ("ux", "ui", "perf", "performance", "slow", "usability")):
            return 1
        if any(k in cat for k in ("praise", "feature", "positive", "request", "other", "general")):
            return 2

    if "rating" in row and pd.notna(row["rating"]):
        rating = float(row["rating"])
        text = str(row.get("review_text", "")).lower()
        if rating <= 2.0 and any(w in text for w in ("crash", "freeze", "stuck", "error", "login", "payment", "fail")):
            return 0
        if rating <= 3.0:
            return 1
        return 2

    return None


def create_starter_sample_df(n_per_class: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    bugs = [
        "App crashes immediately on launch after update",
        "Payment loop keeps spinning and fails at checkout",
        "Login OTP screen freezes and throws a network error",
        "Blank white screen when opening orders after v2.14",
        "App force closes whenever I tap submit button",
    ]
    ux = [
        "Scrolling through the feed feels laggy and slow",
        "Battery drains fast while browsing in background",
        "New layout is confusing and harder to navigate",
        "Images take too long to load on mobile data",
        "Font size is too small on compact screens",
    ]
    praise = [
        "Love this app, super smooth and reliable every day",
        "Great update, dark mode looks clean and helpful",
        "Fast checkout and helpful support team, 5 stars",
        "Wish you could add export to CSV in a future update",
        "Best app in this category, works great for me",
    ]

    rows = []
    for _ in range(n_per_class):
        rows.append({"review_text": rng.choice(bugs), "label": 0, "app_version": "v2.14"})
        rows.append({"review_text": rng.choice(ux), "label": 1, "app_version": "v2.13"})
        rows.append({"review_text": rng.choice(praise), "label": 2, "app_version": "v2.12"})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Prepare and split app review dataset.")
    parser.add_argument("--input", type=str, default="data/raw_reviews.csv", help="Path to raw CSV")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output folder")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_path.exists():
        df = pd.read_csv(input_path)
        rename_map = {}
        for col in df.columns:
            low = col.lower().strip()
            if low in ("review", "content", "text", "body", "reviewdescription"):
                rename_map[col] = "review_text"
            elif low in ("score", "stars", "im:rating"):
                rename_map[col] = "rating"
            elif low in ("version", "im:version", "appversion"):
                rename_map[col] = "app_version"
        df = df.rename(columns=rename_map)
    else:
        print(f"[INFO] '{input_path}' not found. Creating starter sample dataset for pipeline verification.")
        df = create_starter_sample_df()

    if "review_text" not in df.columns:
        raise ValueError("Dataset must contain a review text column (e.g., review_text, content, or text).")

    df["clean_text"] = df["review_text"].apply(clean_text)
    df["label"] = df.apply(infer_label_from_row, axis=1)

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["clean_text"].str.len() >= 3].drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

    if "app_version" not in df.columns:
        df["app_version"] = "unknown"
    else:
        df["app_version"] = df["app_version"].fillna("unknown").astype(str)

    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["label"],
    )

    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    full_path = out_dir / "clean_reviews.csv"

    df.to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Saved clean dataset ({len(df)} rows) -> {full_path}")
    print(f"Train split ({len(train_df)} rows) -> {train_path}")
    print(f"Test split  ({len(test_df)} rows) -> {test_path}")
    print("\nClass distribution (Test Set):")
    print(test_df["label"].map(LABEL_MAP).value_counts())


if __name__ == "__main__":
    main()