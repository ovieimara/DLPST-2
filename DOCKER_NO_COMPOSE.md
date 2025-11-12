# Docker Without docker-compose - Complete Guide

## 📋 Overview

This guide shows how to use the Docker image **without docker-compose**.
All commands use standard `docker` CLI only.

---

## 🚀 Quick Start (No docker-compose)

```bash
# 1. Build the image
docker build -t swin-unetr-segmentation:latest .

# 2. Run the container
docker run -d \
  --name swin-unetr \
  --gpus all \
  --shm-size=8g \
  -v "$(pwd)/data/basePart:/app/data/basePart:ro" \
  -v "$(pwd)/data/extendedPart_copy:/app/data/extendedPart_copy:ro" \
  -v "$(pwd)/outputs:/app/data/swin_unetr_finetune_output" \
  -v "$(pwd)/configs/config.yaml:/app/configs/config.yaml" \
  -e CUDA_VISIBLE_DEVICES=0 \
  swin-unetr-segmentation:latest \
  sleep infinity

# 3. Train
docker exec -it swin-unetr python train.py --config configs/config.yaml

# 4. Evaluate
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble
```

---

## 🔨 Step-by-Step Instructions

### **Step 1: Build Docker Image**

```bash
cd swin_unetr_refactored

# Build the image
docker build -t swin-unetr-segmentation:latest .
```

**Expected output:**
```
Step 1/X : FROM nvcr.io/nvidia/pytorch:23.10-py3
...
Successfully tagged swin-unetr-segmentation:latest
```

**Verify build:**
```bash
docker images | grep swin-unetr
```

---

### **Step 2: Prepare Your Data**

Organize your data:
```
swin_unetr_refactored/
├── data/
│   ├── basePart/         # Your training data
│   └── extendedPart_copy/ # Your test data
├── outputs/               # Will be created for results
└── configs/
    └── config.yaml
```

**Create outputs directory:**
```bash
mkdir -p outputs
```

---

### **Step 3: Run Container**

**Basic run command:**
```bash
docker run -d \
  --name swin-unetr \
  --gpus all \
  --shm-size=8g \
  -v "$(pwd)/data/basePart:/app/data/basePart:ro" \
  -v "$(pwd)/data/extendedPart_copy:/app/data/extendedPart_copy:ro" \
  -v "$(pwd)/outputs:/app/data/swin_unetr_finetune_output" \
  -v "$(pwd)/configs/config.yaml:/app/configs/config.yaml" \
  -e CUDA_VISIBLE_DEVICES=0 \
  swin-unetr-segmentation:latest \
  sleep infinity
```

**Explanation of flags:**
- `-d` - Run in background (detached)
- `--name swin-unetr` - Container name
- `--gpus all` - Enable all GPUs
- `--shm-size=8g` - Shared memory (important for DataLoader)
- `-v` - Mount volumes (your data and outputs)
- `-e` - Environment variables
- `sleep infinity` - Keep container running

**Verify container is running:**
```bash
docker ps | grep swin-unetr
```

---

### **Step 4: Enter Container**

```bash
docker exec -it swin-unetr bash
```

You're now inside the container at `/app`:
```bash
# Inside container
pwd  # Should show: /app
ls   # Should show: train.py, evaluate.py, configs/, utils/, etc.
```

---

### **Step 5: Train Models**

**From inside container:**
```bash
python train.py --config configs/config.yaml
```

**Or from host (without entering container):**
```bash
docker exec -it swin-unetr python train.py --config configs/config.yaml
```

**Train specific fold:**
```bash
docker exec -it swin-unetr python train.py --config configs/config.yaml --fold 0
```

---

### **Step 6: Evaluate Models**

**With ensemble (recommended):**
```bash
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble --save-predictions
```

**Single fold:**
```bash
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --fold 0
```

---

### **Step 7: View Results**

Results are in the mounted `outputs/` directory:

```bash
# View from host
ls -lh outputs/
cat outputs/test_results/test_summary.csv

# Or from inside container
docker exec -it swin-unetr ls -lh /app/data/swin_unetr_finetune_output/
```

---

## 🎯 Common Operations

### **Start Container**
```bash
docker start swin-unetr
```

### **Stop Container**
```bash
docker stop swin-unetr
```

### **Remove Container**
```bash
docker stop swin-unetr
docker rm swin-unetr
```

### **View Logs**
```bash
docker logs -f swin-unetr
```

### **Monitor GPU**
```bash
# From host
nvidia-smi

# From inside container
docker exec -it swin-unetr nvidia-smi
```

### **Check Container Status**
```bash
docker ps -a | grep swin-unetr
```

---

## 📊 Volume Mounting Options

### **Minimal (Required)**
```bash
docker run -d \
  --name swin-unetr \
  --gpus all \
  --shm-size=8g \
  -v "$(pwd)/data/basePart:/app/data/basePart:ro" \
  -v "$(pwd)/outputs:/app/data/swin_unetr_finetune_output" \
  swin-unetr-segmentation:latest \
  sleep infinity
```

### **Full (All Options)**
```bash
docker run -d \
  --name swin-unetr \
  --gpus all \
  --shm-size=8g \
  -v "$(pwd)/data/basePart:/app/data/basePart:ro" \
  -v "$(pwd)/data/extendedPart_copy:/app/data/extendedPart_copy:ro" \
  -v "$(pwd)/pretrained_models:/app/pretrained_models:ro" \
  -v "$(pwd)/outputs:/app/data/swin_unetr_finetune_output" \
  -v "$(pwd)/configs/config.yaml:/app/configs/config.yaml" \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e WANDB_API_KEY=${WANDB_API_KEY} \
  swin-unetr-segmentation:latest \
  sleep infinity
```

### **With Absolute Paths**
```bash
docker run -d \
  --name swin-unetr \
  --gpus all \
  --shm-size=8g \
  -v "/home/user/data/basePart:/app/data/basePart:ro" \
  -v "/home/user/outputs:/app/data/swin_unetr_finetune_output" \
  swin-unetr-segmentation:latest \
  sleep infinity
```

---

## 🔧 Advanced Usage

### **Multiple GPUs**
```bash
docker run -d \
  --name swin-unetr \
  --gpus '"device=0,1,2,3"' \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  ...
```

### **Specific GPU**
```bash
docker run -d \
  --name swin-unetr \
  --gpus '"device=1"' \
  -e CUDA_VISIBLE_DEVICES=1 \
  ...
```

### **More Memory**
```bash
docker run -d \
  --name swin-unetr \
  --gpus all \
  --shm-size=16g \  # Increased from 8g
  --memory=32g \     # Container memory limit
  ...
```

### **Interactive Mode**
```bash
docker run -it \
  --name swin-unetr \
  --gpus all \
  --rm \  # Remove after exit
  -v "$(pwd)/data/basePart:/app/data/basePart:ro" \
  -v "$(pwd)/outputs:/app/data/swin_unetr_finetune_output" \
  swin-unetr-segmentation:latest \
  bash
```

---

## 🎨 Complete Workflow Example

### **Setup**
```bash
cd swin_unetr_refactored

# Build image
docker build -t swin-unetr-segmentation:latest .

# Create outputs directory
mkdir -p outputs

# Verify data structure
ls data/basePart/
ls data/extendedPart_copy/
```

### **Run Training**
```bash
# Start container
docker run -d \
  --name swin-unetr \
  --gpus all \
  --shm-size=8g \
  -v "$(pwd)/data/basePart:/app/data/basePart:ro" \
  -v "$(pwd)/data/extendedPart_copy:/app/data/extendedPart_copy:ro" \
  -v "$(pwd)/outputs:/app/data/swin_unetr_finetune_output" \
  -v "$(pwd)/configs/config.yaml:/app/configs/config.yaml" \
  swin-unetr-segmentation:latest \
  sleep infinity

# Train all folds
docker exec -it swin-unetr python train.py --config configs/config.yaml

# Or train in background
docker exec -d swin-unetr python train.py --config configs/config.yaml

# Monitor progress
docker exec -it swin-unetr tail -f /app/data/swin_unetr_finetune_output/train.log
```

### **Evaluate**
```bash
# After training completes
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble --save-predictions

# View results
cat outputs/test_results/test_summary.csv
```

### **Cleanup**
```bash
# Stop and remove container
docker stop swin-unetr
docker rm swin-unetr

# Optional: Remove image
docker rmi swin-unetr-segmentation:latest
```

---

## 🐛 Troubleshooting

### **Container Won't Start**
```bash
# Check GPU access
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi

# If fails, install nvidia-docker2
sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

### **Permission Denied on Outputs**
```bash
# Fix permissions
sudo chown -R $USER:$USER outputs/
```

### **Container Exits Immediately**
```bash
# Check logs
docker logs swin-unetr

# Run interactively to debug
docker run -it --gpus all --rm swin-unetr-segmentation:latest bash
```

### **Out of Memory**
```bash
# Increase shared memory
docker run -d --shm-size=16g ...

# Or reduce batch size in config.yaml
```

### **Volume Not Mounting**
```bash
# Use absolute paths
docker run -d \
  -v "/full/path/to/data:/app/data/basePart:ro" \
  ...

# Check paths exist
ls "$(pwd)/data/basePart"
```

---

## 📝 Useful Scripts

### **start.sh**
```bash
#!/bin/bash
docker run -d \
  --name swin-unetr \
  --gpus all \
  --shm-size=8g \
  -v "$(pwd)/data/basePart:/app/data/basePart:ro" \
  -v "$(pwd)/data/extendedPart_copy:/app/data/extendedPart_copy:ro" \
  -v "$(pwd)/outputs:/app/data/swin_unetr_finetune_output" \
  -v "$(pwd)/configs/config.yaml:/app/configs/config.yaml" \
  -e CUDA_VISIBLE_DEVICES=0 \
  swin-unetr-segmentation:latest \
  sleep infinity
```

### **train.sh**
```bash
#!/bin/bash
docker exec -it swin-unetr python train.py --config configs/config.yaml "$@"
```

### **evaluate.sh**
```bash
#!/bin/bash
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml "$@"
```

### **stop.sh**
```bash
#!/bin/bash
docker stop swin-unetr
docker rm swin-unetr
```

**Usage:**
```bash
chmod +x *.sh
./start.sh
./train.sh
./evaluate.sh --ensemble
./stop.sh
```

---

## 🎓 Key Differences from docker-compose

| Feature | docker-compose | docker run |
|---------|---------------|------------|
| Command | `docker-compose up -d` | `docker run -d ...` |
| Stop | `docker-compose down` | `docker stop name` |
| Volumes | Defined in YAML | `-v` flags |
| GPU | Defined in YAML | `--gpus` flag |
| Env vars | `.env` file | `-e` flags |
| Config | `docker-compose.yml` | Command line |

---

## ✅ Best Practices

1. **Use absolute paths** if relative paths cause issues
2. **Always set `--shm-size`** for DataLoader stability
3. **Use `-d`** for background training
4. **Mount outputs** to persist results
5. **Use `sleep infinity`** to keep container running
6. **Create helper scripts** for common operations
7. **Check GPU access** before building
8. **Use meaningful names** for containers

---

## 📚 Summary

### **Quick Reference**

```bash
# Build
docker build -t swin-unetr-segmentation:latest .

# Run
docker run -d --name swin-unetr --gpus all --shm-size=8g \
  -v "$(pwd)/data/basePart:/app/data/basePart:ro" \
  -v "$(pwd)/outputs:/app/data/swin_unetr_finetune_output" \
  swin-unetr-segmentation:latest sleep infinity

# Train
docker exec -it swin-unetr python train.py --config configs/config.yaml

# Evaluate
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble

# Stop
docker stop swin-unetr && docker rm swin-unetr
```

---

**You can use Docker without docker-compose!** Just use the `docker run` commands shown above. 🐳
