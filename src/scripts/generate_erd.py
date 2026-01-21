from eralchemy2 import render_er
import os

def generate_erd():
    # Define paths
    data_dir = "data"
    db_path = os.path.join(data_dir, "photographer.db")
    output_path = "db_schema.png"

    if not os.path.exists(db_path):
        print(f"Database file not found at {db_path}")
        print("Please run the ingestion script first.")
        return

    # Generate the ERD
    try:
        render_er(f"sqlite:///{db_path}", output_path)
        print(f"Successfully generated ERD at {output_path}")
    except Exception as e:
        print(f"Failed to generate ERD. Error: {e}")

if __name__ == "__main__":
    generate_erd()
