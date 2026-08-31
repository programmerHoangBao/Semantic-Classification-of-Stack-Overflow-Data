import pandas as pd
from collections import Counter


train_path = "./data/train.parquet"
val_path = "./data/val.parquet"
test_path = "./data/test.parquet"


def load_data():
    df_train = pd.read_parquet(train_path)
    df_val = pd.read_parquet(val_path)
    df_test = pd.read_parquet(test_path)

    return df_train, df_val, df_test


def calculate_unique(df, column):
    series = df[column]

    # Nếu cột chứa list/tuple/ndarray
    if series.apply(
        lambda x: isinstance(x, (list, tuple)) or hasattr(x, "tolist")
    ).any():

        normalized = series.apply(
            lambda x: tuple(x.tolist())
            if hasattr(x, "tolist")
            else tuple(x)
            if isinstance(x, (list, tuple))
            else x
        )

        return normalized.nunique()

    return series.nunique()


def analyze_general_dataset(df, name):
    print("\n" + "=" * 80)
    print(f"DATASET: {name}")
    print("=" * 80)

    print(f"\nNumber of samples: {len(df):,}")

    print("\nColumns:")
    for i, column in enumerate(df.columns, start=1):
        print(f"  {i}. {column}")

    print("\nData types:")
    print(df.dtypes)

    print("\nColumn information:")

    column_info = []

    for column in df.columns:
        column_info.append({
            "Column": column,
            "Data Type": str(df[column].dtype),
            "Non-Null": df[column].notna().sum(),
            "Null": df[column].isna().sum(),
            "Unique": calculate_unique(df, column)
        })

    print(
        pd.DataFrame(column_info).to_string(index=False)
    )


def analyze_feature_tags(df, name):
    print("\n" + "=" * 80)
    print(f"TAG ANALYSIS: {name}")
    print("=" * 80)

    if "tags" not in df.columns:
        print("\nColumn 'tags' does not exist.")
        return None

    tag_counter = Counter()

    invalid_rows = 0

    for tags in df["tags"]:

        if isinstance(tags, (list, tuple)):
            tag_counter.update(tags)

        elif hasattr(tags, "tolist"):
            tag_counter.update(tags.tolist())

        else:
            invalid_rows += 1

    unique_tags = sorted(tag_counter.keys())

    print(f"\nNumber of unique tags: {len(unique_tags):,}")

    print("\nUnique tags:")
    print(unique_tags)

    tag_frequency = pd.DataFrame(
        tag_counter.items(),
        columns=["Tag", "Frequency"]
    )

    tag_frequency = tag_frequency.sort_values(
        by="Frequency",
        ascending=False
    ).reset_index(drop=True)

    print("\nTag frequency:")
    print(
        tag_frequency.to_string(index=False)
    )

    print("\nTag statistics:")

    print(
        f"  Total tag occurrences : "
        f"{sum(tag_counter.values()):,}"
    )

    print(
        f"  Unique tags           : "
        f"{len(unique_tags):,}"
    )

    print(
        f"  Invalid tags rows     : "
        f"{invalid_rows:,}"
    )

    if len(df) > 0:

        tag_counts_per_sample = df["tags"].apply(
            lambda x:
                len(x)
                if isinstance(x, (list, tuple))
                else len(x.tolist())
                if hasattr(x, "tolist")
                else 0
        )

        print(
            f"  Average tags/sample  : "
            f"{tag_counts_per_sample.mean():.2f}"
        )

        print(
            f"  Min tags/sample      : "
            f"{tag_counts_per_sample.min()}"
        )

        print(
            f"  Max tags/sample      : "
            f"{tag_counts_per_sample.max()}"
        )

    return tag_frequency


def main():
    df_train, df_val, df_test = load_data()

    print("\n" + "=" * 80)
    print("DATASET SUMMARY")
    print("=" * 80)

    print(f"\nTraining   : {len(df_train):,} samples")
    print(f"Validation : {len(df_val):,} samples")
    print(f"Testing    : {len(df_test):,} samples")

    analyze_general_dataset(df_train, "TRAIN")
    analyze_general_dataset(df_val, "VALIDATION")
    analyze_general_dataset(df_test, "TEST")

    train_tag_frequency = analyze_feature_tags(df_train, "TRAIN")
    val_tag_frequency = analyze_feature_tags(df_val, "VALIDATION")
    test_tag_frequency = analyze_feature_tags(df_test, "TEST")

if __name__ == "__main__":
    main()