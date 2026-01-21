import boto3
import os
import pandas as pd
from tqdm import tqdm


access_key = os.getenv("S3_FOTOWA_ACCESS_KEY")
secret_key = os.getenv("S3_FOTOWA_SECRET_KEY")
region = os.getenv("S3_FOTOWA_REGION")

bucket_name = os.getenv("S3_FOTOWA_BUCKET_NAME")

# Create S3 client with credentials
s3 = boto3.client(
    "s3",
    aws_access_key_id=access_key,
    aws_secret_access_key=secret_key,
    region_name=region
)

# Define paths
csv_file_path = "data/portfolios_with_s3_path.csv"
download_base_dir = "/mnt/md0/data/sonanh/fotowa_images"

# Create download directory if it doesn't exist
os.makedirs(download_base_dir, exist_ok=True)

# Read the CSV file
try:
    df = pd.read_csv(csv_file_path)
except FileNotFoundError:
    print(f"Error: The file {csv_file_path} was not found.")
    exit()

# Check if 'image_path' column exists
if 'image_path' not in df.columns:
    print(f"Error: 'image_path' column not found in {csv_file_path}.")
    exit()

# Iterate over the rows and download files
for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="Downloading images"):
    object_key = row['image_path']
    if pd.isna(object_key):
        print(f"Skipping row {index + 2} due to missing image_path.")
        continue

    download_path = os.path.join(download_base_dir, object_key)
    
    # Create subdirectories if they don't exist
    os.makedirs(os.path.dirname(download_path), exist_ok=True)

    try:
        s3.download_file(bucket_name, object_key, download_path)
    except Exception as e:
        print(f"Failed to download {object_key}. Error: {e}")

print("\nDownload process finished.")
