# Medical Image Segmentation with SwinUNETR - Docker Image
# Based on NVIDIA PyTorch container for GPU support

FROM nvcr.io/nvidia/pytorch:23.10-py3

# Set working directory to /app (as requested)
WORKDIR /app

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install minimal system dependencies (unzip is installed by PyTorch base, but kept here for robustness)
RUN apt-get update && apt-get install -y \
    git \
    wget \
    vim \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt /app/requirements.txt

# --- INSTALL PYTHON BASE DEPENDENCIES ---
# Install base requirements (MONAI, Torch, etc.). 
RUN pip install --no-cache-dir -r requirements.txt

# --- WANDB FIX AND CUSTOM SETUP ---
# CRITICAL: Upgrade pydantic BEFORE running custom setup to avoid W&B serialization warnings/errors.
# Also install 'requests' as it's often needed for external file downloads.
RUN pip install pydantic==1.10.12 requests

# Copy custom setup script
COPY setup_swin_unetr.py .

# Run the setup script: this will install scikit-image, manage directories,
# and automatically DOWNLOAD AND EXTRACT the pretrained checkpoint.
# This replaces the need for the manual wget/unzip commands later.
RUN python setup_swin_unetr.py

# --- COPY PROJECT FILES (Code) ---
COPY configs/ /app/configs/
COPY utils/ /app/utils/
COPY loss_functions.py /app/loss_functions.py
COPY train.py /app/train.py
COPY evaluate.py /app/evaluate.py

# Create directories for data and outputs (already handled by setup_swin_unetr.py, but safe to leave mkdir -p for mounts)
RUN mkdir -p /app/data/basePart \
    /app/data/extendedPart_copy \
    /app/checkpoints \
    /app/pretrained_models

# Set permissions
RUN chmod -R 755 /app

# Expose port for tensorboard/jupyter if needed
EXPOSE 6006 8888

# Default command
CMD ["/bin/bash"]
