#!/bin/bash
# Linux setup script — installs miniconda and creates 'wan2gp' conda env
# Usage: ./setup-linux.sh [--skip-lora-download]

set -e

SKIP_LORA_DOWNLOAD=false

for arg in "$@"; do
    case $arg in
        --skip-lora-download) SKIP_LORA_DOWNLOAD=true ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

echo "===== Wan2GP Setup Script ====="

CONDA="$HOME/miniconda/bin/conda"

# Install miniconda if not present
if [ ! -f "$CONDA" ]; then
    echo "Installing miniconda..."
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$HOME/miniconda"
    rm /tmp/miniconda.sh
    "$CONDA" init bash
else
    echo "miniconda already installed, skipping."
fi

# Accept Anaconda terms of service for channels
echo "Accepting Anaconda terms of service..."
$CONDA tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
$CONDA tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

# Create or update the wan2gp conda env
if ! "$CONDA" env list | grep -q "^wan2gp "; then
    echo "Creating conda environment 'wan2gp' with Python 3.10..."
    "$CONDA" create -n wan2gp python=3.10 -y
else
    echo "Conda environment 'wan2gp' already exists, skipping creation."
fi

# Setup Wan2GP itself
$CONDA run -n wan2gp --live-stream pip install torch==2.10.0 torchvision torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu130
$CONDA run -n wan2gp --live-stream pip install -r requirements.txt

# Download LoRA models unless skipped
if [ "$SKIP_LORA_DOWNLOAD" = false ]; then
    echo "Downloading LoRA models..."

    # improved_klein.safetensors
    if [ ! -f "loras/flux2_klein_9b/improved_klein.safetensors" ]; then
        echo "Downloading improved_klein.safetensors..."
        mkdir -p "loras/flux2_klein_9b"
        curl -L -o "loras/flux2_klein_9b/improved_klein.safetensors" \
            "https://www.dropbox.com/scl/fi/v48q3apj77w4o6g61yugc/improved_klein.safetensors?rlkey=qqx97pc3hd2djtiep82qm7fj4&e=1&st=tyvoiz7g&dl=1"
    else
        echo "improved_klein.safetensors already exists, skipping."
    fi

    # Flux2-Klein-9B-consistency-V2.safetensors
    if [ ! -f "loras/flux2_klein_9b/Flux2-Klein-9B-consistency-V2.safetensors" ]; then
        echo "Downloading Flux2-Klein-9B-consistency-V2.safetensors..."
        mkdir -p "loras/flux2_klein_9b"
        curl -L -o "loras/flux2_klein_9b/Flux2-Klein-9B-consistency-V2.safetensors" \
            "https://huggingface.co/dx8152/Flux2-Klein-9B-Consistency/resolve/main/Flux2-Klein-9B-consistency-V2.safetensors"
    else
        echo "Flux2-Klein-9B-consistency-V2.safetensors already exists, skipping."
    fi

    # krea2_improved.safetensors
    if [ ! -f "loras/krea2/krea2_improved.safetensors" ]; then
        echo "Downloading krea2_improved.safetensors..."
        mkdir -p "loras/krea2"
        curl -L -o "loras/krea2/krea2_improved.safetensors" \
            "https://www.dropbox.com/scl/fi/az6ks3wdiio38bd6ffttf/krea2_improved.safetensors?rlkey=vmuvyjtkb2oxcmawan65zz26m&st=2dv9khsj&dl=1"
    else
        echo "krea2_improved.safetensors already exists, skipping."
    fi
else
    echo "Skipping LoRA downloads (--skip-lora-download specified)"
fi

# Optional DLSS 5 runtime: native Linux supports the experimental DLSS Frame
# Generation x2 worker (Neural Rendering requires Windows or WSL). Follows the
# documented flow in docs/DLSS5.md: checksum-verified worker archive plus the
# NVIDIA runtime from the pinned official NVIDIA DLSS SDK.
install_dlss5_linux() {
    local base_url="https://github.com/DeepBeepMeep/dlss5-visual-enhancer/releases/download/wangp-linux-v0.1.0"
    local archive="WanGP-DLSSG-linux-x86_64-v0.1.0.tar.gz"

    echo "Downloading DLSS Frame Generation worker..."
    curl -L -f -o "$archive" "$base_url/$archive" || return 1
    curl -L -f -o SHA256SUMS.txt "$base_url/SHA256SUMS.txt" || return 1
    echo "Verifying checksums..."
    sha256sum -c SHA256SUMS.txt || return 1

    echo "Extracting worker into dlss5/..."
    mkdir -p dlss5
    tar -xzf "$archive" -C dlss5 || return 1

    echo "Fetching pinned NVIDIA DLSS runtime from the official NVIDIA SDK..."
    if [ ! -d NVIDIA-DLSS ]; then
        git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/DLSS.git NVIDIA-DLSS || return 1
    fi
    git -C NVIDIA-DLSS sparse-checkout set include lib/Linux_x86_64 || return 1
    git -C NVIDIA-DLSS checkout 9981c6350dc58c0ce21f024fd65e31e851c31689 || return 1
    cp NVIDIA-DLSS/lib/Linux_x86_64/rel/libnvidia-ngx-dlssg.so.310.9.16 dlss5/dlssg/ || return 1
    cp NVIDIA-DLSS/LICENSE.txt dlss5/dlssg/LICENSE-NVIDIA-DLSS-Linux.txt || return 1

    echo "Probing DLSS Frame Generation capability..."
    ./dlss5/dlssg/dlssg-worker --probe || echo "Worker probe reported issues; see docs/DLSS5.md"
    return 0
}

echo ""
echo "===== Optional DLSS 5 Runtime ====="
echo "DLSS 5 Neural Rendering requires Windows (or WSL via the Windows worker)."
echo "Native Linux supports the experimental DLSS Frame Generation x2 worker only."
echo "See docs/DLSS5.md for the license and security warning."
read -r -p "Install the experimental Linux DLSS Frame Generation worker now? [y/N]: " INSTALL_DLSS5
if [[ "$INSTALL_DLSS5" =~ ^[Yy]$ ]]; then
    if install_dlss5_linux; then
        echo "DLSS 5 Frame Generation worker installed. Restart WanGP and select it in temporal postprocessing."
    else
        echo "DLSS 5 installation failed. See docs/DLSS5.md for the manual steps."
    fi
else
    echo "Skipping DLSS 5 runtime. See docs/DLSS5.md to install it later."
fi

echo "===== Setup complete ====="
