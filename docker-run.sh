#!/bin/bash
##############################################################################
# Docker Run Script - Custom for your volume mounts
##############################################################################

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

print_info() { echo -e "${GREEN}[✓]${NC} $1"; }
print_warn() { echo -e "${YELLOW}[!]${NC} $1"; }
print_error() { echo -e "${RED}[✗]${NC} $1"; }

echo "========================================="
echo "Starting Docker Container"
echo "========================================="
echo ""

CONTAINER_NAME="swin-unetr"
IMAGE_NAME="swin-unetr-segmentation:latest"

# Check if container already exists
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    print_warn "Container ${CONTAINER_NAME} already exists"
    read -p "Remove and recreate? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        docker stop ${CONTAINER_NAME} 2>/dev/null || true
        docker rm ${CONTAINER_NAME} 2>/dev/null || true
    else
        print_info "Starting existing container..."
        docker start ${CONTAINER_NAME}
        exit 0
    fi
fi

print_info "Starting container: ${CONTAINER_NAME}"

# Run container with your volume mounts
docker run -d \
  --name ${CONTAINER_NAME} \
  --gpus all \
  --shm-size=8g \
  -v /space/fast/oim/:/app/data \
  -v /space/fast/oim/swin_unetr/checkpoints:/app/checkpoints \
  -v /space/fast/oim/swin_unetr/evaluation_results:/app/evaluation_results \
  -v /space/fast/oim/swin_unetr/logs:/app/logs \
  -v /space/fast/oim/tmp:/tmp \
  -e TMPDIR=/tmp \
  -e WANDB_API_KEY=${WANDB_API_KEY:-73f66e8da508de3e63f94f90f3b29039f63d6152} \
  ${IMAGE_NAME} \
  sleep infinity

if [ $? -eq 0 ]; then
    print_info "Container started successfully!"
    echo ""
    echo "Your volume mounts:"
    echo "  /space/fast/oim/ → /app/data"
    echo "  checkpoints → /app/checkpoints"
    echo "  evaluation_results → /app/evaluation_results"
    echo "  logs → /app/logs"
    echo ""
    echo "Next steps:"
    echo "  docker exec -it ${CONTAINER_NAME} bash"
    echo "  docker exec -it ${CONTAINER_NAME} python train.py --config configs/config.yaml"
    echo ""
else
    print_error "Failed to start container"
    exit 1
fi
