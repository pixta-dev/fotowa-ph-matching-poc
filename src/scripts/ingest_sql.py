import pandas as pd
from sqlalchemy import create_engine
import os
import glob
from tqdm import tqdm

def ingest_data():
    # Define paths
    data_dir = "data"
    db_path = os.path.join(data_dir, "photographer.db")

    # Create a SQLAlchemy engine
    engine = create_engine(f"sqlite:///{db_path}")

    # Find all CSV files in the data directory
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))

    if not csv_files:
        print(f"No CSV files found in the '{data_dir}' directory.")
        return

    print(f"Found {len(csv_files)} CSV files to ingest.")

    # Ingest each CSV file into the database
    for file_path in tqdm(csv_files, desc="Ingesting CSV files"):
        table_name = os.path.splitext(os.path.basename(file_path))[0]
        try:
            df = pd.read_csv(file_path)
            # Use the filename (without extension) as the table name
            df.to_sql(table_name, engine, if_exists='replace', index=False)
            print(f"Successfully ingested {os.path.basename(file_path)} into '{table_name}' table.")
        except Exception as e:
            print(f"Failed to ingest {os.path.basename(file_path)}. Error: {e}")

    print(f"\nData ingestion complete. Database is at {db_path}")

if __name__ == "__main__":
    ingest_data()
