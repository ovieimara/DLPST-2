# File: setup_swin_unetr.py
"""
Complete setup script for Swin UNETR training and evaluation
Run this script to install dependencies and prepare the environment
"""

import subprocess
import sys
from pathlib import Path
import urllib.request
import zipfile
import os

def install_requirements():
    """Install required packages"""
    requirements = [
        "torch>=1.12.0",
        "torchvision>=0.13.0",
        "monai[all]>=1.0.0",
        "nibabel>=3.2.0",
        "pandas>=1.3.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "tqdm>=4.62.0",
        "wandb>=0.12.0",
        "scipy>=1.7.0",
        "scikit-image>=0.19.0",
    ]
    
    print("Installing required packages...")
    for req in requirements:
        print(f"Installing {req}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", req])
    
    print("All packages installed successfully!")

def create_directory_structure():
    """Create necessary directories"""
    directories = [
        "checkpoints_swin_unetr",
        "evaluation_results",
        "logs",
        "data",
        "configs",
        "pretrained_models"  # Add this directory for pretrained weights
    ]
    
    for dir_name in directories:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {dir_name}")

def download_file(url, filename):
    """Download a file from a URL with progress indication."""
    def progress_hook(block_num, block_size, total_size):
        if total_size > 0:
            percent = min(100, (block_num * block_size * 100) // total_size)
            sys.stdout.write(f"\rDownloading {filename}: {percent}%")
            sys.stdout.flush()

    print(f"Starting download from {url}")
    try:
        urllib.request.urlretrieve(url, filename, reporthook=progress_hook)
        print(f"\nDownloaded {filename}")
        return True
    except Exception as e:
        print(f"\nFailed to download {filename}: {e}")
        return False

def download_and_extract_pretrained_weights():
    """Download and extract the specific pretrained Swin UNETR weights."""
    # URL and expected local paths
    # url = "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/fold0_f48_ep300_4gpu_dice0_8854.zip"
    url = "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/fold1_f48_ep300_4gpu_dice0_9059.zip"
    # zip_filename = "pretrained_models/fold0_f48_ep300_4gpu_dice0_8854.zip"
    zip_filename = "pretrained_models/fold1_f48_ep300_4gpu_dice0_9059.zip"
    # extracted_filename_base = "fold0_f48_ep300_4gpu_dice0_8854" # Common base name
    extracted_filename_base = "fold1_f48_ep300_4gpu_dice0_9059"
    final_model_filename = f"pretrained_models/{extracted_filename_base}.pt" # Assume .pt extension

    # Check if the final model file already exists
    if Path(final_model_filename).exists():
        print(f"Pretrained weights already exist at {final_model_filename}. Skipping download.")
        return

    print("Downloading pretrained Swin UNETR weights...")
    
    # Ensure the download directory exists
    Path("pretrained_models").mkdir(parents=True, exist_ok=True)

    # Download the zip file
    if not download_file(url, zip_filename):
        print("Could not download the pretrained weights zip file.")
        return

    # Extract the zip file
    print(f"Extracting {zip_filename}...")
    try:
        with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
            # Extract all contents to the pretrained_models directory
            zip_ref.extractall("pretrained_models")
        print(f"Extracted to pretrained_models/")
        
        # Try to find the extracted .pt or .pth file
        extracted_file = None
        for member in Path("pretrained_models").iterdir():
            if member.name.startswith(extracted_filename_base) and member.suffix in ['.pt', '.pth']:
                extracted_file = member
                break

        if extracted_file:
            # Rename to a consistent name if needed (optional, but helpful)
            if extracted_file.name != f"{extracted_filename_base}.pt":
                 target_path = Path(final_model_filename)
                 if not target_path.exists(): # Avoid overwriting if target already exists with correct name
                     extracted_file.rename(target_path)
                     print(f"Renamed extracted file to {final_model_filename}")
                 else:
                     print(f"Target file {final_model_filename} already exists, using it.")
            else:
                print(f"Found extracted model file: {extracted_file}")
        else:
            print(f"Warning: Could not find the expected .pt/.pth file ({extracted_filename_base}.pt or .pth) after extraction. Please check the contents of pretrained_models/.")

        # Optionally, remove the zip file after extraction
        # Path(zip_filename).unlink()
        # print(f"Removed temporary zip file {zip_filename}")

    except zipfile.BadZipFile:
        print(f"Error: The file {zip_filename} is not a valid zip file.")
    except Exception as e:
        print(f"Error extracting {zip_filename}: {e}")

    print("Pretrained weights setup complete (if download/extraction succeeded).")


# --- Keep your existing SwinUNETR download function, or replace it ---
# The function below is from your original script, but it initializes a model
# which might not be necessary if you're downloading a specific checkpoint.
# We'll keep it for completeness, but the new function above is the key addition.
def download_pretrained_weights_old(): 
    """Download pretrained Swin UNETR weights from MONAI (old method)"""
    import torch
    from monai.networks.nets import SwinUNETR
    
    print("Downloading pretrained Swin UNETR weights (old method)...")
    
    # This will download pretrained weights if available
    try:
        model = SwinUNETR(
            img_size=(96, 96, 96),
            in_channels=1,
            out_channels=2,
            feature_size=48,
            use_checkpoint=True,
        )
        
        # Save initial model for reference
        torch.save(model.state_dict(), "checkpoints_swin_unetr/swin_unetr_initial.pth")
        print("Initial model weights saved!")
        
    except Exception as e:
        print(f"Could not download pretrained weights (old method): {e}")
        print("Training will start from scratch.")

if __name__ == "__main__":
    print("Setting up Swin UNETR environment...")
    
    install_requirements()
    create_directory_structure()
    
    # --- Call the new automated download function ---
    download_and_extract_pretrained_weights()
    
    # --- You can optionally keep the old method, but it's likely not needed ---
    # download_pretrained_weights_old() 
    
    print("\nSetup complete! You can now run:")
    print("1. python swin_unetr_train.py --data_dir /path/to/data")
    print("2. python swin_unetr_evaluate.py --model_path checkpoints_swin_unetr/best_model.pth --data_dir /path/to/data")
