"""Download Numerai v5.2 dataset files."""

from numerapi import NumerAPI

def download_numerai_data():
    """Download required data files for training."""
    napi = NumerAPI()
    
    # List of files to download
    files_to_download = [
        "v5.2/features.json",
        "v5.2/downsampled_full.parquet",
        "v5.2/downsampled_full_benchmark_models.parquet",
    ]
    
    print("Starting Numerai data download...")
    print("This may take 10-30 minutes depending on your connection.\n")
    
    for file_path in files_to_download:
        try:
            print(f"Downloading {file_path}...")
            napi.download_dataset(file_path)
            print(f"✓ Downloaded {file_path}\n")
        except Exception as e:
            print(f"✗ Error downloading {file_path}: {e}\n")
    
    print("Download complete! You can now run the training pipeline.")

if __name__ == "__main__":
    download_numerai_data()
