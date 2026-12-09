from pathlib import Path
import pandas as pd
import numpy as np


# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
REPORTS_DIR = PROJECT_DIR / "reports"

CHUNK_SIZE = 50000


# ==========================================
# 2. DISCOVER CSV FILES
# ==========================================

def discover_csv_files():

    if not DATA_DIR.exists():
        print("ERROR: Data folder does not exist.")
        return []

    csv_files = list(DATA_DIR.rglob("*.csv"))

    return csv_files


# ==========================================
# 3. VALIDATE DATASET
# ==========================================

def validate_dataset(file_path):

    total_rows = 0
    columns = []
    duplicate_rows = 0

    missing_counts = {}
    infinite_counts = {}
    label_counts = {}
    data_types = {}

    try:

        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            encoding="utf-8",
            encoding_errors="replace",
            low_memory=False
        ):

            # Clean column names
            chunk.columns = (
                chunk.columns.astype(str).str.strip()
            )

            total_rows += len(chunk)
            columns = list(chunk.columns)

            # Check duplicate rows within each chunk
            duplicate_rows += int(chunk.duplicated().sum())

            # Check missing values
            missing = chunk.isnull().sum()

            for column, count in missing.items():

                missing_counts[column] = (
                    missing_counts.get(column, 0) + int(count)
                )

            # Check infinite values
            numeric_data = chunk.select_dtypes(
                include=[np.number]
            )

            if not numeric_data.empty:

                infinite_array = np.isinf(
                    numeric_data.to_numpy(
                        dtype=float,
                        na_value=np.nan
                    )
                )

                infinite_sums = infinite_array.sum(axis=0)

                for column, count in zip(
                    numeric_data.columns,
                    infinite_sums
                ):

                    infinite_counts[column] = (
                        infinite_counts.get(column, 0) + int(count)
                    )

            # Detect label column
            label_column = next(
                (
                    column for column in chunk.columns
                    if column.strip().lower() == "label"
                ),
                None
            )

            if label_column is not None:

                counts = (
                    chunk[label_column]
                    .fillna("MISSING")
                    .astype(str)
                    .value_counts()
                )

                for label, count in counts.items():

                    label_counts[label] = (
                        label_counts.get(label, 0) + int(count)
                    )

            # Collect column data types
            for column, dtype in chunk.dtypes.items():

                data_types[column] = str(dtype)
        return {
            "file_name": file_path.name,
            "total_rows": total_rows,
            "total_columns": len(columns or []),
            "duplicate_rows": duplicate_rows,
            "missing_values": sum(missing_counts.values()),
            "infinite_values": sum(infinite_counts.values()),
            "status": "SUCCESS",
            "missing_details": missing_counts,
            "infinite_details": infinite_counts,
            "label_details": label_counts,
            "data_types": data_types
        }
    except Exception as error:
        print(f"\nVALIDATION ERROR: {error}") 
        return {
            "file_name": file_path.name,
            "total_rows": total_rows,
            "total_columns": len(columns or []),
            "duplicate_rows": duplicate_rows,
            "missing_values": sum(missing_counts.values()),
            "infinite_values": sum(infinite_counts.values()),
            "status": f"FAILED: {error}",
            "missing_details": missing_counts,
            "infinite_details": infinite_counts,
            "label_details": label_counts,
            "data_types": data_types
        }
# ==========================================
# 4. GENERATE VALIDATION REPORTS
# ==========================================

def generate_reports(results):

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    missing_rows = []
    infinite_rows = []
    label_rows = []
    type_rows = []

    for result in results:

        summary_rows.append({
            "File": result["file_name"],
            "Rows": result["total_rows"],
            "Columns": result["total_columns"],
            "Duplicates": result["duplicate_rows"],
            "Missing Values": result["missing_values"],
            "Infinite Values": result["infinite_values"],
            "Status": result["status"]
        })

        for column, count in result["missing_details"].items():

            missing_rows.append({
                "File": result["file_name"],
                "Column": column,
                "Missing Count": count
            })

        for column, count in result["infinite_details"].items():

            infinite_rows.append({
                "File": result["file_name"],
                "Column": column,
                "Infinite Count": count
            })

        for label, count in result["label_details"].items():

            label_rows.append({
                "File": result["file_name"],
                "Label": label,
                "Count": count
            })

        for column, dtype in result["data_types"].items():

            type_rows.append({
                "File": result["file_name"],
                "Column": column,
                "Data Type": dtype
            })

    # Save validation summary
    pd.DataFrame(summary_rows).to_csv(
        REPORTS_DIR / "validation_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Save missing values report
    pd.DataFrame(missing_rows).to_csv(
        REPORTS_DIR / "missing_values_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Save infinite values report
    pd.DataFrame(infinite_rows).to_csv(
        REPORTS_DIR / "infinite_values_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Save attack distribution report
    pd.DataFrame(label_rows).to_csv(
        REPORTS_DIR / "attack_distribution_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Save data types report
    pd.DataFrame(type_rows).to_csv(
        REPORTS_DIR / "data_types_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nAll validation reports were saved in:")
    print(REPORTS_DIR)


# ==========================================
# 5. MAIN PROGRAM
# ==========================================

def main():

    print("\nAI IDS/IPS - DATA QUALITY VALIDATION")
    print("=" * 65)

    csv_files = discover_csv_files()

    if not csv_files:

        print("No CSV files found.")
        return

    results = []

    print(f"\nTotal CSV files found: {len(csv_files)}")

    for index, file_path in enumerate(csv_files, start=1):

        print(f"\n[{index}/{len(csv_files)}] Validating: {file_path.name}")

        result = validate_dataset(file_path)
        results.append(result)

        print("Status:", result["status"])

    # Generate reports
    generate_reports(results)

    successful = sum(
        1 for result in results
        if result["status"] == "SUCCESS"
    )

    failed = len(results) - successful

    print("\n" + "=" * 65)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 65)
    print(f"Total files: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    print("=" * 65)


# ==========================================
# 6. RUN PROGRAM
# ==========================================

if __name__ == "__main__":
    main()