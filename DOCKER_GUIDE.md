# Docker Deployment Guide

Complete guide for running the Medical Image Segmentation pipeline in Docker.

## 🐳 Quick Start

```bash
# 1. Build the Docker image
docker-compose build

# 2. Start the container
docker-compose up -d

# 3. Enter the container
docker exec -it swin-unetr bash

# 4. Train your model
python train.py --config configs/config.yaml

# 5. Evaluate on test set
python evaluate.py --config configs/config.yaml --ensemble --save-predictions
```

---

## 📋 Prerequisites

### Required
- Docker (version 20.10+)
- Docker Compose (version 2.0+)
- NVIDIA Docker runtime (for GPU support)
- NVIDIA GPU with CUDA support

### Check Your Setup
```bash
# Check Docker
docker --version

# Check Docker Compose
docker-compose --version

# Check NVIDIA Docker
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

---

## 📦 Project Structure for Docker

```
your-project/
├── swin_unetr_refactored/        # Main project directory
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── .dockerignore
│   ├── .env.example
│   ├── configs/
│   ├── utils/
│   ├── train.py
│   ├── evaluate.py
│   └── requirements.txt
├── data/                          # Your data (mounted as volume)
│   ├── basePart/                 # Training data
│   └── extendedPart_copy/        # Test data
├── pretrained_models/             # Pre-trained weights (optional)
└── outputs/                       # Results (persisted)
```

---

## 🚀 Setup Instructions

### Step 1: Prepare Your Environment

```bash
# Navigate to project directory
cd swin_unetr_refactored

# Copy environment file
cp .env.example .env

# Edit .env with your settings
vim .env
```

Edit `.env`:
```bash
WANDB_API_KEY=your_actual_key_here  # Optional
CUDA_VISIBLE_DEVICES=0              # GPU to use
```

### Step 2: Organize Your Data

Ensure your data follows this structure:
```
../data/basePart/
├── patient001/
│   └── MR_StorT2/
│       ├── image.nii.gz
│       └── mask_CTVT_427.nii.gz
└── patient002/
    └── ...

../data/extendedPart_copy/
└── [same structure for test data]
```

### Step 3: Build Docker Image

```bash
# Build the image (takes ~5-10 minutes first time)
docker-compose build

# Verify the image
docker images | grep swin-unetr
```

### Step 4: Start Container

```bash
# Start in detached mode
docker-compose up -d

# Check container is running
docker ps | grep swin-unetr
```

---

## 💻 Using the Container

### Interactive Shell
```bash
# Enter the container
docker exec -it swin-unetr bash

# You're now inside the container at /workspace
ls -la
```

### Run Training
```bash
# Inside container
python train.py --config configs/config.yaml

# Or from outside
docker exec -it swin-unetr python train.py --config configs/config.yaml
```

### Run Evaluation
```bash
# Inside container
python evaluate.py --config configs/config.yaml --ensemble --save-predictions

# Or from outside
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble
```

### Run Specific Fold
```bash
# Train only fold 0
docker exec -it swin-unetr python train.py --config configs/config.yaml --fold 0

# Evaluate only fold 0
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --fold 0
```

---

## 📊 Monitoring and Logs

### View Logs
```bash
# Container logs
docker-compose logs -f swin-unetr

# Training logs (if redirected)
docker exec -it swin-unetr tail -f /workspace/data/swin_unetr_finetune_output/train.log
```

### Monitor GPU
```bash
# From host
watch -n 1 nvidia-smi

# From inside container
docker exec -it swin-unetr nvidia-smi
```

### Check Output Files
```bash
# Results are in ./outputs/ on host (mounted volume)
ls -lh outputs/

# View training progress
cat outputs/cv_folds.json

# View test results
cat outputs/test_results/test_summary.csv
```

---

## 🔧 Configuration

### Edit Configuration
You can edit `configs/config.yaml` on your host machine, and changes will be reflected in the container (it's mounted as a volume).

```bash
# Edit on host
vim configs/config.yaml

# Changes are immediately available in container
docker exec -it swin-unetr cat configs/config.yaml
```

### Using Different Configs
```bash
# Create a new config
cp configs/config.yaml configs/experiment2.yaml

# Edit the new config
vim configs/experiment2.yaml

# Mount it and run
docker exec -it swin-unetr python train.py --config configs/experiment2.yaml
```

---

## 🔄 Container Management

### Start/Stop
```bash
# Start container
docker-compose up -d

# Stop container (keeps data)
docker-compose stop

# Stop and remove container
docker-compose down

# Remove everything including volumes (⚠️ deletes data!)
docker-compose down -v
```

### Restart Container
```bash
docker-compose restart
```

### View Container Status
```bash
docker-compose ps
```

---

## 💾 Data Persistence

Data is persisted through Docker volumes:

**Mounted Volumes:**
- `./data/basePart` → `/workspace/data/basePart` (training data, read-only)
- `./data/extendedPart_copy` → `/workspace/data/extendedPart_copy` (test data, read-only)
- `./outputs` → `/workspace/data/swin_unetr_finetune_output` (results, read-write)
- `./configs/config.yaml` → `/workspace/configs/config.yaml` (config, read-write)

**What Persists:**
- ✅ Trained models (in `./outputs/`)
- ✅ Checkpoints (in `./outputs/`)
- ✅ Test results (in `./outputs/test_results/`)
- ✅ Configuration changes

**What Doesn't Persist (unless backed up):**
- ❌ Python packages (reinstalled on rebuild)
- ❌ System modifications inside container

---

## 🎯 Common Use Cases

### Use Case 1: Quick Test Run
```bash
# Start container
docker-compose up -d

# Test with one fold
docker exec -it swin-unetr python train.py --config configs/config.yaml --fold 0

# Evaluate
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --fold 0

# Check results
cat outputs/test_results/test_summary.csv
```

### Use Case 2: Full Production Run
```bash
# Start container
docker-compose up -d

# Train all folds (runs in background)
docker exec -d swin-unetr python train.py --config configs/config.yaml

# Monitor progress
docker exec -it swin-unetr tail -f /workspace/data/swin_unetr_finetune_output/train.log

# After training completes, evaluate
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble --save-predictions
```

### Use Case 3: Multiple Experiments
```bash
# Experiment 1
docker exec -it swin-unetr python train.py --config configs/exp1.yaml
docker exec -it swin-unetr python evaluate.py --config configs/exp1.yaml --ensemble

# Experiment 2
docker exec -it swin-unetr python train.py --config configs/exp2.yaml
docker exec -it swin-unetr python evaluate.py --config configs/exp2.yaml --ensemble

# Compare results
cat outputs/test_results/test_summary.csv
```

### Use Case 4: Interactive Development
```bash
# Enter container with bash
docker exec -it swin-unetr bash

# Now you have full access
python  # Start Python
vim train.py  # Edit files
jupyter lab --allow-root --ip=0.0.0.0  # Start Jupyter
```

---

## 🐛 Troubleshooting

### Issue: GPU Not Detected
```bash
# Check NVIDIA Docker runtime
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi

# If fails, install nvidia-docker2
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

### Issue: Out of Memory
Edit `docker-compose.yml`:
```yaml
shm_size: '16gb'  # Increase from 8gb
```

Then restart:
```bash
docker-compose down
docker-compose up -d
```

### Issue: Permission Denied on Outputs
```bash
# Fix permissions on host
sudo chown -R $USER:$USER outputs/
```

### Issue: Container Won't Start
```bash
# Check logs
docker-compose logs swin-unetr

# Check system resources
docker system df

# Clean up if needed
docker system prune -a
```

### Issue: Slow Data Loading
Check if data is on fast storage (SSD). If using HDD:
```yaml
# In config.yaml
system:
  num_workers: 2  # Reduce from 4
```

---

## 📈 Performance Optimization

### Multi-GPU Training
Edit `docker-compose.yml`:
```yaml
environment:
  - CUDA_VISIBLE_DEVICES=0,1,2,3  # Use multiple GPUs
```

Note: Code currently doesn't use DataParallel. You'll need to modify `train.py` for multi-GPU.

### Faster Build Times
```bash
# Use BuildKit
DOCKER_BUILDKIT=1 docker-compose build

# Cache from registry (if you push to one)
docker-compose build --cache-from your-registry/swin-unetr:latest
```

### Reduce Image Size
Already optimized, but you can:
- Remove unnecessary packages from Dockerfile
- Use multi-stage builds (for production)

---

## 🔒 Security Best Practices

1. **Don't run as root in production**
   ```dockerfile
   # Add to Dockerfile
   RUN useradd -m -u 1000 user
   USER user
   ```

2. **Use specific version tags**
   ```dockerfile
   FROM nvcr.io/nvidia/pytorch:23.10-py3  # Not 'latest'
   ```

3. **Scan for vulnerabilities**
   ```bash
   docker scan swin-unetr-segmentation:latest
   ```

---

## 📦 Backup and Export

### Export Trained Models
```bash
# Models are already in ./outputs/ on host
tar -czf trained_models_$(date +%Y%m%d).tar.gz outputs/
```

### Save Docker Image
```bash
# Save image to file
docker save swin-unetr-segmentation:latest | gzip > swin-unetr-image.tar.gz

# Load on another machine
docker load < swin-unetr-image.tar.gz
```

### Export Results
```bash
# Results are in ./outputs/
cp -r outputs/ /backup/location/
```

---

## 🚢 Deployment to Cloud

### AWS ECS
```bash
# Tag for ECR
docker tag swin-unetr-segmentation:latest YOUR_ECR_REGISTRY/swin-unetr:latest

# Push to ECR
docker push YOUR_ECR_REGISTRY/swin-unetr:latest
```

### Google Cloud Run
```bash
# Tag for GCR
docker tag swin-unetr-segmentation:latest gcr.io/YOUR_PROJECT/swin-unetr:latest

# Push to GCR
docker push gcr.io/YOUR_PROJECT/swin-unetr:latest
```

### Azure Container Instances
```bash
# Tag for ACR
docker tag swin-unetr-segmentation:latest YOUR_ACR.azurecr.io/swin-unetr:latest

# Push to ACR
docker push YOUR_ACR.azurecr.io/swin-unetr:latest
```

---

## 📚 Additional Resources

- **Docker Docs**: https://docs.docker.com/
- **NVIDIA Docker**: https://github.com/NVIDIA/nvidia-docker
- **MONAI Docker**: https://docs.monai.io/en/stable/installation.html#docker

---

## ✅ Checklist

Before running in production:

- [ ] GPU drivers installed and working
- [ ] NVIDIA Docker runtime installed
- [ ] Data organized in correct structure
- [ ] Config file edited with correct paths
- [ ] `.env` file created with API keys
- [ ] Sufficient disk space for outputs
- [ ] Tested with single fold first
- [ ] Monitoring set up (GPU, disk space)

---

## 🎉 Summary

Docker deployment provides:
- ✅ Consistent environment across machines
- ✅ Easy setup and reproducibility
- ✅ Isolated from host system
- ✅ Easy to scale and deploy
- ✅ All dependencies included

**Happy training in Docker! 🐳**
