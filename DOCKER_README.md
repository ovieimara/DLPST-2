# Medical Image Segmentation - Docker Edition 🐳

Complete Docker deployment for medical image segmentation using SwinUNETR.

## 🚀 Quick Start (Choose Your Method)

### **Option A: Without docker-compose** (Recommended if you can't use compose)

```bash
# 1. Build Docker image
docker build -t swin-unetr-segmentation:latest .

# 2. Start container (using helper script)
bash docker-run.sh

# 3. Train
docker exec -it swin-unetr python train.py --config configs/config.yaml
```

### **Option B: With docker-compose** (If available)

```bash
# 1. Build Docker image
docker-compose build

# 2. Start container
docker-compose up -d

# 3. Train
docker exec -it swin-unetr python train.py --config configs/config.yaml
```

**⚠️ Can't use docker-compose?** See **[DOCKER_NO_COMPOSE.md](DOCKER_NO_COMPOSE.md)** for complete guide!

## 📦 What's Included

### Core Files
- ✅ `Dockerfile` - Docker image definition (uses /app as working directory)
- ✅ `docker-compose.yml` - Orchestration config (optional)
- ✅ `docker-run.sh` - **Start container without docker-compose** ⭐
- ✅ `docker-stop.sh` - **Stop container helper script** ⭐
- ✅ `.dockerignore` - Build optimization
- ✅ `.env.example` - Environment template
- ✅ `build_docker.sh` - Build automation script
- ✅ `DOCKER_NO_COMPOSE.md` - **Complete guide for no docker-compose** ⭐
- ✅ `DOCKER_GUIDE.md` - Complete Docker documentation

### Application Files
- ✅ `train.py` - Training script (275 lines)
- ✅ `evaluate.py` - Evaluation script (450+ lines)
- ✅ `configs/config.yaml` - Configuration
- ✅ `utils/` - Utility modules
- ✅ `requirements.txt` - Python dependencies

### Documentation
- ✅ `INDEX.md` - Navigation guide
- ✅ `README.md` - Full documentation
- ✅ `QUICKSTART.md` - Quick start guide
- ✅ `EVALUATION_GUIDE.md` - Evaluation guide
- ✅ `DOCKER_GUIDE.md` - **Complete Docker documentation** ⭐

## 📋 Prerequisites

### Required
- Docker 20.10+
- Docker Compose 2.0+
- NVIDIA GPU with CUDA support
- NVIDIA Docker runtime

### Quick Check
```bash
docker --version
docker-compose --version
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

## 🎯 Usage

### Setup Environment
```bash
# Copy environment template
cp .env.example .env

# Edit with your settings
vim .env
```

### Build Image
```bash
# Simple build
bash build_docker.sh

# Build with tag
bash build_docker.sh -t v1.0.0

# Build and push to registry
bash build_docker.sh -r myregistry/swin-unetr -p
```

### Start Container
```bash
# Start in background
docker-compose up -d

# Check status
docker-compose ps
```

### Run Training
```bash
# Enter container
docker exec -it swin-unetr bash

# Inside container - run training
python train.py --config configs/config.yaml

# Or run from outside
docker exec -it swin-unetr python train.py --config configs/config.yaml
```

### Run Evaluation
```bash
# With ensemble (recommended)
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble --save-predictions

# Single fold
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --fold 0
```

## 📂 Directory Structure

```
your-project/
├── swin_unetr_refactored/    # This directory
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── build_docker.sh
│   ├── configs/
│   ├── utils/
│   ├── train.py
│   ├── evaluate.py
│   └── [documentation files]
├── data/                      # Mount your data here
│   ├── basePart/             # Training data
│   └── extendedPart_copy/    # Test data
├── pretrained_models/         # Pre-trained weights (optional)
└── outputs/                   # Results (persisted)
```

## 🔧 Configuration

### Edit Config File
```bash
# Config is mounted as volume - edit on host
vim configs/config.yaml

# Changes are immediately reflected in container
```

### Key Settings to Update
```yaml
data:
  base_dir: "data/basePart"              # Training data path
  test_dir: "data/extendedPart_copy"     # Test data path
  
system:
  num_workers: 4                          # Adjust for your CPU
  
training:
  batch_size: 1                          # Adjust for your GPU
```

## 📊 Monitoring

### View Logs
```bash
# Container logs
docker-compose logs -f

# Training progress
docker exec -it swin-unetr tail -f data/swin_unetr_finetune_output/train.log
```

### Check GPU Usage
```bash
# From host
watch -n 1 nvidia-smi

# From container
docker exec -it swin-unetr nvidia-smi
```

### Check Results
```bash
# Results are in ./outputs/ on host
ls -lh outputs/
cat outputs/test_results/test_summary.csv
```

## 💾 Data Volumes

Docker mounts these directories:
- `./data/basePart` → Training data (read-only)
- `./data/extendedPart_copy` → Test data (read-only)
- `./outputs` → Results (persisted)
- `./configs/config.yaml` → Configuration (editable)

**Everything in `./outputs/` persists between container restarts.**

## 🐛 Troubleshooting

### GPU Not Found
```bash
# Check NVIDIA Docker
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi

# If fails, restart Docker
sudo systemctl restart docker
```

### Out of Memory
```bash
# Edit docker-compose.yml
shm_size: '16gb'  # Increase from 8gb

# Restart container
docker-compose restart
```

### Permission Issues
```bash
# Fix output permissions
sudo chown -R $USER:$USER outputs/
```

## 📚 Complete Documentation

For detailed information, see:
- **[DOCKER_GUIDE.md](DOCKER_GUIDE.md)** - Complete Docker documentation ⭐
- **[README.md](README.md)** - Application documentation
- **[EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)** - Evaluation guide
- **[QUICKSTART.md](QUICKSTART.md)** - Non-Docker quick start

## 🎯 Common Workflows

### Quick Test
```bash
docker-compose up -d
docker exec -it swin-unetr python train.py --config configs/config.yaml --fold 0
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --fold 0
```

### Full Production Run
```bash
docker-compose up -d
docker exec -d swin-unetr python train.py --config configs/config.yaml
# Wait for training to complete
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble --save-predictions
```

### Multiple Experiments
```bash
# Copy and edit configs
cp configs/config.yaml configs/exp1.yaml
cp configs/config.yaml configs/exp2.yaml

# Run experiments
docker exec -it swin-unetr python train.py --config configs/exp1.yaml
docker exec -it swin-unetr python evaluate.py --config configs/exp1.yaml --ensemble

docker exec -it swin-unetr python train.py --config configs/exp2.yaml
docker exec -it swin-unetr python evaluate.py --config configs/exp2.yaml --ensemble
```

## 🛑 Stopping and Cleaning Up

```bash
# Stop container (keeps data)
docker-compose stop

# Stop and remove container (data persists in volumes)
docker-compose down

# Remove everything including volumes (⚠️ DELETES DATA!)
docker-compose down -v
```

## ✅ Advantages of Docker

- ✅ **Consistent environment** across machines
- ✅ **No dependency conflicts** with host system
- ✅ **Easy deployment** to cloud/cluster
- ✅ **Reproducible** experiments
- ✅ **Isolated** from host system
- ✅ **GPU support** built-in
- ✅ **All dependencies** included

## 🎉 Ready to Go!

Everything is set up and ready. Just:

1. **Build**: `bash build_docker.sh`
2. **Start**: `docker-compose up -d`
3. **Train**: `docker exec -it swin-unetr python train.py --config configs/config.yaml`
4. **Evaluate**: `docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble`

See **DOCKER_GUIDE.md** for complete documentation!

Happy training in Docker! 🐳🚀
