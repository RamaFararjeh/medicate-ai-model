import pandas as pd

# Input: raw Kaggle dataset (diseases + 0/1 symptoms)
INPUT_FILE = "disease_symptom_data.csv"

# Output: cleaned dataset for training
OUTPUT_FILE = "data_clean.csv"


def main():
    print(f"[INFO] Loading data from: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)

    print("\n[INFO] First 5 rows:")
    print(df.head())

    print("\n[INFO] Columns:")
    print(list(df.columns))

    print("\n[INFO] Shape (rows, columns):", df.shape)

    print("\n[INFO] Missing values per column:")
    print(df.isna().sum())

    # 1) Ensure first column is the disease label
    label_col = df.columns[0]
    print(f"\n[INFO] Current disease column name: {label_col}")

    df = df.rename(columns={label_col: "disease"})

    # Drop rows with no disease label (just in case)
    df = df.dropna(subset=["disease"])

    # 2) Drop symptom columns that are always 0 (never occur)
    symptom_cols = df.columns[1:]  # everything except "disease"
    zero_symptoms = [c for c in symptom_cols if df[c].sum() == 0]

    print(f"\n[INFO] Number of symptom columns that are always 0: {len(zero_symptoms)}")
    if zero_symptoms:
        print("[INFO] Dropping those columns (they carry no information).")
        df = df.drop(columns=zero_symptoms)

    # Update symptom list after dropping
    symptom_cols = df.columns[1:]

    # 3) Drop duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"\n[INFO] Number of duplicate rows removed: {before - after}")

    # 4) Inspect disease distribution
    disease_counts = df["disease"].value_counts()
    print("\n[INFO] Sample disease counts (top 20):")
    print(disease_counts.head(20))

    # 5) Remove very rare diseases (e.g., < 3 samples)
    rare_diseases = disease_counts[disease_counts < 3].index
    print(f"\n[INFO] Number of very rare diseases (< 3 samples): {len(rare_diseases)}")

    df = df[~df["disease"].isin(rare_diseases)]

    print("\n[INFO] Final cleaned data shape:", df.shape)

    # 6) Save cleaned dataset
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n[INFO] Cleaned dataset saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
