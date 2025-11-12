# Quick Setup for Your Custom Volume Mounts

## Your Volume Structure

```
Host                                          Container
/space/fast/oim/                         →    /app/data
/space/fast/oim/swin_unetr/checkpoints   →    /app/checkpoints
/space/fast/oim/swin_unetr/evaluation_results → /app/evaluation_results
/space/fast/oim/swin_unetr/logs          →    /app/logs
/space/fast/oim/tmp                      →    /tmp
```

## Setup Files

I've created 2 custom files for you:

1. **docker-run-custom.sh** - Matches your volume mounts
2. **config-custom.yaml** - Paths configured for your mounts

## Quick Start

```bash
# 1. Copy custom files to your project
cp docker-run-custom.sh swin_unetr_refactored/docker-run.sh
cp config-custom.yaml swin_unetr_refactored/configs/config.yaml

# 2. Make executable
chmod +x swin_unetr_refactored/docker-run.sh

# 3. Build image
cd swin_unetr_refactored
docker build -t swin-unetr-segmentation:latest .

# 4. Start container
bash docker-run.sh

# 5. Train
docker exec -it swin-unetr python train.py --config configs/config.yaml
```

## Your Data Structure Should Be

```
/space/fast/oim/
├── basePart/                    # Training data
│   ├── patient001/
│   │   └── MR_StorT2/
│   │       ├── image.nii.gz
│   │       └── mask_CTVT_427.nii.gz
│   └── ...
└── extendedPart_copy/           # Test data
    └── [same structure]
```

## Container Commands

```bash
# Enter container
docker exec -it swin-unetr bash

# Train
docker exec -it swin-unetr python train.py --config configs/config.yaml

# Evaluate
docker exec -it swin-unetr python evaluate.py --config configs/config.yaml --ensemble

# Check logs
docker exec -it swin-unetr ls /app/logs

# Check checkpoints
docker exec -it swin-unetr ls /app/checkpoints
```

## Results Location

After training:
- Checkpoints: `/space/fast/oim/swin_unetr/checkpoints/`
- Logs: `/space/fast/oim/swin_unetr/logs/`
- Evaluation: `/space/fast/oim/swin_unetr/evaluation_results/`

## Stop Container

```bash
docker stop swin-unetr
docker rm swin-unetr
```
