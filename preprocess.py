from pathlib import Path
import pandas as pd
import numpy as np
import sqlite3

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "processed_data"

CHUNK_SIZE = 50000

# Columns that contain missing or infinite values
TARGET_NUMERIC_COLUMNS = [
    "Flow Bytes/s",
    "Flow Packets/s"
]


# ==========================================
# 2. CALCULATE GLOBAL MEDIANS
# ==========================================

def calculate_global_medians(file_path):

    print("\nCalculating global medians...")

    values = {col: [] for col in TARGET_NUMERIC_COLUMNS}

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        encoding="utf-8",
        encoding_errors="replace"
    ):

        chunk.columns = chunk.columns.str.strip()

        for col in TARGET_NUMERIC_COLUMNS:

            if col not in chunk.columns:
                continue

            series = pd.to_numeric(
                chunk[col],
                errors="coerce"
            )

            series = series.replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna()

            if not series.empty:
                values[col].append(
                    series.to_numpy(dtype=np.float64)
                )

    medians = {}

    for col in TARGET_NUMERIC_COLUMNS:

        if values[col]:
            all_values = np.concatenate(values[col])
            medians[col] = float(np.median(all_values))
        else:
            medians[col] = 0.0

        print(f"{col} median: {medians[col]}")

    return medians


# ==========================================
# 3. FIX ATTACK LABELS
# ==========================================

def clean_labels(chunk):

    label_col = next(
        (col for col in chunk.columns if col.lower() == "label"),
        None
    )

    if label_col is not None:

        chunk[label_col] = chunk[label_col].astype("string")

        chunk[label_col] = (
            chunk[label_col]
            .str.replace("\ufffd", "-", regex=False)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    return chunk


# ==========================================
# 4. PREPROCESS ONE DATASET
# ==========================================

def preprocess_dataset(file_path):

    print("\n" + "=" * 65)
    print(f"Processing: {file_path.name}")
    print("=" * 65)

    output_file = OUTPUT_DIR / f"cleaned_{file_path.name}"

    temporary_output = OUTPUT_DIR / f"temp_{file_path.name}"

    database_file = OUTPUT_DIR / f"dedup_{file_path.stem}.db"

    total_rows = 0
    total_duplicates = 0
    total_missing_fixed = 0
    total_infinite_fixed = 0

    connection = None

    try:

        # Step 1: Calculate medians using all rows
        medians = calculate_global_medians(file_path)

        # Step 2: Prepare disk-based duplicate detection
        if database_file.exists():
            database_file.unlink()

        connection = sqlite3.connect(database_file)

        connection.execute(
            "CREATE TABLE seen_rows (row_hash BLOB PRIMARY KEY)"
        )

        # Step 3: Read and process chunks
        for chunk_number, chunk in enumerate(
            pd.read_csv(
                file_path,
                chunksize=CHUNK_SIZE,
                low_memory=False,
                encoding="utf-8",
                encoding_errors="replace"
            ),
            start=1
        ):

            print(f"Processing chunk {chunk_number}...")

            chunk.columns = chunk.columns.str.strip()

            # Convert known numeric columns
            for col in TARGET_NUMERIC_COLUMNS:

                if col in chunk.columns:
                    chunk[col] = pd.to_numeric(
                        chunk[col],
                        errors="coerce"
                    )
            # Replace infinite values
            numeric_columns = chunk.select_dtypes(
                include=[np.number]
            ).columns

            infinite_count = int(
                np.isinf(
                    chunk[numeric_columns].to_numpy()
                ).sum()
            )

            total_infinite_fixed += infinite_count

            chunk[numeric_columns] = chunk[numeric_columns].replace(
                [np.inf, -np.inf],
                np.nan
            )

            # Count missing values
            missing_before = int(chunk.isna().sum().sum())

            # Remove rows without a label
            label_col = next(
                (col for col in chunk.columns if col.lower() == "label"),
                None
            )

            if label_col is not None:
                chunk = chunk.dropna(subset=[label_col])

            # Fill numeric missing values
            for col, median_value in medians.items():

                if col in chunk.columns:
                    chunk[col] = chunk[col].fillna(median_value)

            # Fill other numeric missing values
            numeric_columns = chunk.select_dtypes(
                include=[np.number]
            ).columns

            for col in numeric_columns:

                if chunk[col].isna().any():
                    chunk[col] = chunk[col].fillna(
                        chunk[col].median()
                    )

            # Fill missing text values
            for col in chunk.columns:

                if chunk[col].isna().any() and col != label_col:
                    chunk[col] = chunk[col].fillna("Unknown")

            missing_after = int(chunk.isna().sum().sum())

            total_missing_fixed += max(
                0,
                missing_before - missing_after
            )

            # Standardize attack labels
            chunk = clean_labels(chunk)

            # Step 4: Remove duplicates across all chunks
            hashes = pd.util.hash_pandas_object(
                chunk,
                index=False
            ).to_numpy(dtype="uint64")

            keep_rows = []

            cursor = connection.cursor()

            for row_hash in hashes:

                key = int(row_hash).to_bytes(8, byteorder="big")

                cursor.execute(
                    "INSERT OR IGNORE INTO seen_rows VALUES (?)",
                    (key,)
                )

                keep_rows.append(cursor.rowcount == 1)

            connection.commit()

            before = len(chunk)

            chunk = chunk.loc[keep_rows].copy()

            total_duplicates += before - len(chunk)

            # Step 5: Save processed chunk
            chunk.to_csv(
                temporary_output,
                mode="w" if chunk_number == 1 else "a",
                header=(chunk_number == 1),
                index=False,
                encoding="utf-8"
            )

            total_rows += len(chunk)

            print(f"Rows saved: {len(chunk)}")

        # Step 6: Replace old output only after success
        if temporary_output.exists():
            temporary_output.replace(output_file)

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

        if temporary_output.exists():
            temporary_output.unlink()
        return {
            "file": file_path.name,
            "status": f"FAILED: {error}",
            "rows": total_rows,
            "duplicates_removed": total_duplicates,
            "infinite_fixed": total_infinite_fixed,
            "missing_fixed": total_missing_fixed
        }

    finally:

        if connection is not None:
            connection.close()

        if database_file.exists():
            database_file.unlink()


# ==========================================
# 5. MAIN PROGRAM
# ==========================================

def main():

    print("\nAI IDS/IPS - FINAL DATA PREPROCESSING")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_files = sorted(
        DATA_DIR.rglob("*.csv")
    )

    if not csv_files:
        print("No CSV files found.")
        return

    results = []

    for file_path in csv_files:

        result = preprocess_dataset(file_path)

        results.append(result)

    # Save final summary
    summary_file = OUTPUT_DIR / "preprocessing_summary.csv"

    pd.DataFrame(results).to_csv(
        summary_file,
        index=False,
        encoding="utf-8"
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