#!/bin/bash
##############################################################################
# Docker Run Script - Custom for your volume mounts
##############################################################################
CONTAINER_NAME=swin-unetr
docker build -t swin-unetr-segmentation:latest .
bash docker-run.sh
docker exec -it swin-unetr python train.py --config configs/config.yaml
# wandb sweep sweep.yaml
# docker exec -it ${CONTAINER_NAME} wandb agent imaraovie-university-of-stirling/uncategorized/erke2qky
