#!/bin/bash
# Setup script for Hotel Assistant Model environment

set -e

echo "🏨 Setting up Hotel Assistant Model Environment..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Python $required_version or higher is required. Found: $python_version"
    exit 1
fi

echo "✅ Python version $python_version is compatible"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "🔧 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "🔧 Upgrading pip..."
pip install --upgrade pip

# Install PyTorch (with CUDA support if available)
echo "🔧 Installing PyTorch..."
if command -v nvidia-smi &> /dev/null; then
    echo "🎮 NVIDIA GPU detected, installing PyTorch with CUDA support..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
else
    echo "💻 No NVIDIA GPU detected, installing CPU-only PyTorch..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# Install project dependencies
echo "🔧 Installing project dependencies..."
pip install -r requirements.txt

# Install the package in development mode
echo "🔧 Installing hotel-assistant-model package..."
pip install -e .

# Verify installation
echo "🔍 Verifying installation..."
python -c "import hotel_assistant; print('✅ Hotel Assistant package imported successfully')"
python -c "import torch; print(f'✅ PyTorch {torch.__version__} installed')"
python -c "import transformers; print(f'✅ Transformers {transformers.__version__} installed')"

# Check GPU availability
echo "🔍 Checking GPU availability..."
python -c "
import torch
if torch.cuda.is_available():
    print(f'✅ CUDA available with {torch.cuda.device_count()} GPU(s)')
    for i in range(torch.cuda.device_count()):
        print(f'   GPU {i}: {torch.cuda.get_device_name(i)}')
else:
    print('⚠️  CUDA not available, using CPU')
"

# Create directories
echo "🔧 Creating directories..."
mkdir -p logs
mkdir -p outputs
mkdir -p cache

# Set environment variables
echo "🔧 Setting up environment variables..."
cat > .env << EOF
# Hotel Assistant Model Environment Variables
HOTEL_MODEL_PATH=${HOTEL_MODEL_PATH:-/path/to/your/model}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
TOKENIZERS_PARALLELISM=false
PYTHONPATH=\${PYTHONPATH}:./src
EOF

echo "✅ Environment setup completed!"
echo ""
echo "📋 Next steps:"
echo "1. Activate the environment: source venv/bin/activate"
echo "2. Set your model path in .env file"
echo "3. Run tests: python examples/run_tests.py --model-path /path/to/model"
echo "4. Try interactive demo: python examples/interactive_demo.py --model-path /path/to/model"
echo ""
echo "📚 For more information, see README.md"