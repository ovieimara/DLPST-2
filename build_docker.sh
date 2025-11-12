#!/bin/bash
# Docker build and deployment script
# Usage: bash build_docker.sh [options]

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
IMAGE_NAME="swin-unetr-segmentation"
IMAGE_TAG="latest"
BUILD_ARGS=""
PUSH=false
REGISTRY=""

# Function to print colored output
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -t|--tag)
            IMAGE_TAG="$2"
            shift 2
            ;;
        -r|--registry)
            REGISTRY="$2"
            shift 2
            ;;
        -p|--push)
            PUSH=true
            shift
            ;;
        -h|--help)
            echo "Usage: bash build_docker.sh [options]"
            echo ""
            echo "Options:"
            echo "  -t, --tag TAG         Image tag (default: latest)"
            echo "  -r, --registry REG    Registry to push to (e.g., user/repo)"
            echo "  -p, --push            Push image after building"
            echo "  -h, --help            Show this help message"
            echo ""
            echo "Examples:"
            echo "  bash build_docker.sh"
            echo "  bash build_docker.sh -t v1.0.0"
            echo "  bash build_docker.sh -r myregistry/swin-unetr -p"
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Set full image name
if [ -n "$REGISTRY" ]; then
    FULL_IMAGE_NAME="${REGISTRY}:${IMAGE_TAG}"
else
    FULL_IMAGE_NAME="${IMAGE_NAME}:${IMAGE_TAG}"
fi

print_info "============================================"
print_info "Medical Image Segmentation - Docker Build"
print_info "============================================"
echo ""

# Check prerequisites
print_info "Checking prerequisites..."

if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed"
    exit 1
fi
print_info "✓ Docker found: $(docker --version)"

if ! docker info | grep -q "nvidia"; then
    print_warn "NVIDIA Docker runtime not detected (GPU support may not work)"
else
    print_info "✓ NVIDIA Docker runtime detected"
fi

# Check if required files exist
print_info "Checking required files..."
REQUIRED_FILES=("Dockerfile" "docker-compose.yml" "requirements.txt" "train.py" "evaluate.py")
for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$file" ]; then
        print_error "Required file not found: $file"
        exit 1
    fi
done
print_info "✓ All required files present"

echo ""
print_info "Building Docker image: $FULL_IMAGE_NAME"
echo ""

# Build the image
DOCKER_BUILDKIT=1 docker build \
    -t "$FULL_IMAGE_NAME" \
    -f Dockerfile \
    . || {
        print_error "Docker build failed"
        exit 1
    }

print_info "✓ Docker image built successfully"

# Show image details
IMAGE_SIZE=$(docker images "$FULL_IMAGE_NAME" --format "{{.Size}}")
print_info "Image size: $IMAGE_SIZE"

# Tag as latest if not already
if [ "$IMAGE_TAG" != "latest" ]; then
    if [ -n "$REGISTRY" ]; then
        docker tag "$FULL_IMAGE_NAME" "${REGISTRY}:latest"
        print_info "✓ Tagged as ${REGISTRY}:latest"
    else
        docker tag "$FULL_IMAGE_NAME" "${IMAGE_NAME}:latest"
        print_info "✓ Tagged as ${IMAGE_NAME}:latest"
    fi
fi

# Push if requested
if [ "$PUSH" = true ]; then
    if [ -z "$REGISTRY" ]; then
        print_error "Cannot push without registry (-r option)"
        exit 1
    fi
    
    echo ""
    print_info "Pushing image to registry..."
    docker push "$FULL_IMAGE_NAME" || {
        print_error "Failed to push image"
        exit 1
    }
    print_info "✓ Image pushed successfully"
    
    if [ "$IMAGE_TAG" != "latest" ]; then
        docker push "${REGISTRY}:latest" || {
            print_warn "Failed to push latest tag"
        }
    fi
fi

echo ""
print_info "============================================"
print_info "Build Complete!"
print_info "============================================"
echo ""
print_info "Image: $FULL_IMAGE_NAME"
echo ""
print_info "Next steps:"
echo "  1. Test the image:"
echo "     docker run --rm --gpus all -it $FULL_IMAGE_NAME nvidia-smi"
echo ""
echo "  2. Start with docker-compose:"
echo "     docker-compose up -d"
echo ""
echo "  3. Run training:"
echo "     docker exec -it swin-unetr python train.py --config configs/config.yaml"
echo ""
print_info "See DOCKER_GUIDE.md for complete documentation"
echo ""
