import sqlite3
import pandas as pd
import os

DB_PATH = os.path.join("data", "photographer.db")

def explore_db():
    conn = sqlite3.connect(DB_PATH)
    
    print("Tables in the database:")
    tables_df = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
    print(tables_df)
    
    print("\nSchema for 'genres' table:")
    genres_schema = pd.read_sql_query("PRAGMA table_info(genres);", conn)
    print(genres_schema)
    
    print("\nFirst 5 rows of 'genres' table:")
    genres_df = pd.read_sql_query("SELECT * FROM genres LIMIT 5;", conn)
    print(genres_df)

    print("\nSchema for 'portfolios' table:")
    portfolios_schema = pd.read_sql_query("PRAGMA table_info(portfolios);", conn)
    print(portfolios_schema)

    print("\nFirst 5 rows of 'portfolios' table:")
    portfolios_df = pd.read_sql_query("SELECT * FROM portfolios LIMIT 5;", conn)
    print(portfolios_df)

    print("\nSchema for 'portfolios_with_s3_path' table:")
    portfolios_with_s3_path_schema = pd.read_sql_query("PRAGMA table_info(portfolios_with_s3_path);", conn)
    print(portfolios_with_s3_path_schema)

    print("\nFirst 5 rows of 'portfolios_with_s3_path' table:")
    portfolios_with_s3_path_df = pd.read_sql_query("SELECT * FROM portfolios_with_s3_path LIMIT 5;", conn)
    print(portfolios_with_s3_path_df)
    
    print("\nFirst 5 rows of 'portfolios_filled_llm_genres' table:")
    portfolios_filled_llm_genres_df = pd.read_sql_query("SELECT * FROM portfolios_filled_llm_genres LIMIT 5;", conn)
    print(portfolios_filled_llm_genres_df)
    
    conn.close()

if __name__ == "__main__":
    explore_db()
