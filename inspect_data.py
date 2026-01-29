
import kagglehub
import pandas as pd
import os

def download_and_inspect():
    print("Downloading dataset...")
    path = kagglehub.dataset_download("sorkun/aqsoldb-a-curated-aqueous-solubility-dataset")
    print(f"Dataset downloaded to: {path}")

    # Find the CSV file
    csv_file = None
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".csv"):
                csv_file = os.path.join(root, file)
                break
    
    if not csv_file:
        print("No CSV file found!")
        return

    print(f"Reading {csv_file}...")
    df = pd.read_csv(csv_file)
    
    print("\nDataset Info:")
    print(df.info())
    
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nColumns:")
    print(df.columns.tolist())

    # Check for likely feature columns (numerical)
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    print("\nNumeric Columns (Potential Features):")
    print(numeric_cols)

if __name__ == "__main__":
    download_and_inspect()
