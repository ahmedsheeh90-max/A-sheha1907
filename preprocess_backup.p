from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "processed_data"

CHUNK_SIZE = 50000

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================

def preprocess_dataset(file_path):

    print("\n" + "=" * 65)
    print(f"Processing: {file_path.name}")
    print("=" * 65)

    output_file = OUTPUT_DIR / f"cleaned_{file_path.name}"

    total_rows = 0
    total_duplicates = 0
    total_missing_fixed = 0
    total_infinite_fixed = 0

    # Keep numeric medians consistent across chunks
    medians = None
    first_chunk = True

    try:
        reader = pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False,
            encoding="utf-8",
            encoding_errors="replace"
        )

        for chunk_number, chunk in enumerate(reader, start=1):

            print(f"Processing chunk {chunk_number}...")

            # Clean column names
            chunk.columns = chunk.columns.str.strip()

            # Remove accidental spaces from text values
            for col in chunk.select_dtypes(include=["object"]).columns:
                chunk[col] = chunk[col].str.strip()

            # Convert infinite values to NaN
            numeric_cols = chunk.select_dtypes(
                include=[np.number]
            ).columns

            infinite_mask = np.isinf(
                chunk[numeric_cols].to_numpy()
            )

            infinite_count = int(infinite_mask.sum())
            total_infinite_fixed += infinite_count

            chunk[numeric_cols] = chunk[numeric_cols].replace(
                [np.inf, -np.inf],
                np.nan
            )

            # Count missing values before treatment
            missing_before = int(chunk.isna().sum().sum())

            # Preserve the target label
            label_col = next(
                (c for c in chunk.columns if c.lower() == "label"),
                None
            )

            feature_cols = [
                c for c in chunk.columns if c != label_col
            ]

            # Calculate numeric medians
            numeric_features = chunk[feature_cols].select_dtypes(
                include=[np.number]
            ).columns

            if first_chunk:
                medians = chunk[numeric_features].median()
                first_chunk = False

            # Fill missing numeric values
            if medians is not None:
                for col in numeric_features:
                    if col in medians.index:
                        chunk[col] = chunk[col].fillna(medians[col])

            # Fill missing categorical feature values
            categorical_features = chunk[feature_cols].select_dtypes(
                include=["object"]
            ).columns

            for col in categorical_features:
                if chunk[col].isna().any():
                    mode_values = chunk[col].mode(dropna=True)
                    if not mode_values.empty:
                        chunk[col] = chunk[col].fillna(mode_values.iloc[0])
                    else:
                        chunk[col] = chunk[col].fillna("Unknown")

            # Remove rows without a target label
            if label_col is not None:
                chunk = chunk.dropna(subset=[label_col])

            missing_after = int(chunk.isna().sum().sum())
            total_missing_fixed += max(
                0, missing_before - missing_after
            )

            # Remove duplicate rows within this chunk
            before_duplicates = len(chunk)
            chunk = chunk.drop_duplicates()
            duplicates_removed = before_duplicates - len(chunk)

            total_duplicates += duplicates_removed
            total_rows += len(chunk)
 # Save cleaned chunk
            chunk.to_csv(
                output_file,
                mode="w" if chunk_number == 1 else "a",
                header=(chunk_number == 1),
                index=False
            )

            print(f"Rows saved: {len(chunk)}")

        print("\nPreprocessing completed successfully.")
        print(f"Output: {output_file.name}")
        print(f"Rows saved: {total_rows}")
        print(f"Duplicates removed: {total_duplicates}")
        print(f"Infinite values replaced: {total_infinite_fixed}")
        print(f"Missing values handled: {total_missing_fixed}")

        return {
            "file": file_path.name,
            "status": "SUCCESS",
            "rows": total_rows,
            "duplicates_removed": total_duplicates,
            "infinite_fixed": total_infinite_fixed,
            "missing_fixed": total_missing_fixed
        }

    except Exception as error:
        print(f"\nPREPROCESSING ERROR: {error}")

        return {
            "file": file_path.name,
            "status": f"FAILED: {error}",
            "rows": total_rows,
            "duplicates_removed": total_duplicates,
            "infinite_fixed": total_infinite_fixed,
            "missing_fixed": total_missing_fixed
        }


# ==========================================
# 3. MAIN PROGRAM
# ==========================================

def main():

    print("\nAI IDS/IPS - DATA PREPROCESSING")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(DATA_DIR.rglob("*.csv"))

    if not csv_files:
        print("No CSV files found in data folder.")
        return

    results = []

    for file_path in csv_files:
        result = preprocess_dataset(file_path)
        results.append(result)

    # Save preprocessing summary
    summary_file = OUTPUT_DIR / "preprocessing_summary.csv"

    pd.DataFrame(results).to_csv(
        summary_file,
        index=False
    )

    successful = sum(
        1 for result in results
        if result["status"] == "SUCCESS"
    )

    failed = len(results) - successful

    print("\n" + "=" * 65)
    print("FINAL PREPROCESSING SUMMARY")
    print("=" * 65)

    print(f"Total files: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Summary saved: {summary_file}")

    print("=" * 65)


if __name__ == "__main__":
    main()