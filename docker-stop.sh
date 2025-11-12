#!/bin/bash
##############################################################################
# Docker Stop Script
# 
# Stops and optionally removes the container.
#
# Usage: 
#   bash docker-stop.sh           # Just stop
#   bash docker-stop.sh --remove  # Stop and remove
##############################################################################

set -e

CONTAINER_NAME="swin-unetr"
REMOVE=false

# Parse arguments
if [ "$1" == "--remove" ] || [ "$1" == "-r" ]; then
    REMOVE=true
fi

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

print_info() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[!]${NC} $1"
}

echo "========================================="
echo "Stopping Docker Container"
echo "========================================="
echo ""

# Check if container exists
if ! docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    print_warn "Container ${CONTAINER_NAME} does not exist"
    exit 0
fi

# Stop container
if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    print_info "Stopping container: ${CONTAINER_NAME}"
    docker stop ${CONTAINER_NAME}
else
    print_info "Container ${CONTAINER_NAME} is not running"
fi

# Remove if requested
if [ "$REMOVE" = true ]; then
    print_info "Removing container: ${CONTAINER_NAME}"
    docker rm ${CONTAINER_NAME}
    print_info "Container removed"
else
    print_info "Container stopped (use --remove to delete)"
    echo ""
    echo "To start again:"
    echo "  docker start ${CONTAINER_NAME}"
    echo ""
    echo "To remove:"
    echo "  bash docker-stop.sh --remove"
fi

echo ""
