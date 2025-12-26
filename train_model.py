# train_model.py
# ----------------------------------
# This script:
# 1) Loads the cleaned dataset (data_clean.csv)
# 2) Trains a RandomForest classifier to predict disease from symptoms (0/1)
# 3) Saves the trained model to models/symptom_model.pkl
# ----------------------------------

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data_clean.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "symptom_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)


def main():
    # 2. Load cleaned data
    print(f"[INFO] Loading cleaned data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    # First column is the label ("disease"), the rest are symptom features
    label_col = "disease"

    if label_col not in df.columns:
        raise ValueError(f"Expected a 'disease' column in {DATA_PATH}.")

    X = df.drop(columns=[label_col])
    y = df[label_col]

    print("[INFO] Dataset overview:")
    print(f"  Shape: {df.shape}")
    print(f"  Number of features (symptoms): {X.shape[1]}")
    print(f"  Number of classes (diseases): {y.nunique()}")

    # 3. Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,  # keep disease distribution similar in train & test
    )

    print("\n[INFO] Split done.")
    print(f"  Train size: {X_train.shape[0]}")
    print(f"  Test size : {X_test.shape[0]}")

    # 4. Build and train model
    print("\n[INFO] Training LogisticRegression model...")

    model = LogisticRegression(
        max_iter=1000,
        n_jobs=-1,          # لو أعطى Error على n_jobs احذفي هالسطر
        multi_class="auto"  # يختار أفضل طريقة للـ multi-class تلقائياً
    )

    model.fit(X_train, y_train)

    print("[INFO] Training finished.")


    # 5. Evaluate
    print("\n[INFO] Evaluating on test set...")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n[RESULT] Accuracy: {acc:.4f}\n")

    print("[RESULT] Classification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 6. Save model
    print(f"\n[INFO] Saving model to: {MODEL_PATH}")
    joblib.dump(model, MODEL_PATH)

    print("[INFO] Done. Model is saved and ready to be used by the API.")


if __name__ == "__main__":
    main()
