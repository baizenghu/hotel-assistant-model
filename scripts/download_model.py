#!/usr/bin/env python3
"""
Utility script to download or validate model files.
"""

import argparse
import os
import sys
from pathlib import Path


def check_model_structure(model_path):
    """Check if the model directory has the required structure."""
    model_path = Path(model_path)
    
    required_files = [
        "config.json",
        "tokenizer_config.json", 
        "tokenizer.json",
        "vocab.json"
    ]
    
    # Check for model weight files (either .safetensors or .bin)
    weight_patterns = ["*.safetensors", "*.bin"]
    
    print(f"🔍 Checking model structure at: {model_path}")
    
    if not model_path.exists():
        print(f"❌ Model directory does not exist: {model_path}")
        return False
    
    missing_files = []
    for file in required_files:
        file_path = model_path / file
        if file_path.exists():
            print(f"✅ Found: {file}")
        else:
            print(f"❌ Missing: {file}")
            missing_files.append(file)
    
    # Check for weight files
    weight_files = []
    for pattern in weight_patterns:
        weight_files.extend(model_path.glob(pattern))
    
    if weight_files:
        print(f"✅ Found {len(weight_files)} weight file(s):")
        for weight_file in weight_files:
            size_mb = weight_file.stat().st_size / (1024 * 1024)
            print(f"   {weight_file.name} ({size_mb:.1f} MB)")
    else:
        print(f"❌ No weight files found (.safetensors or .bin)")
        missing_files.append("model weights")
    
    if missing_files:
        print(f"\n❌ Model validation failed. Missing files:")
        for file in missing_files:
            print(f"   - {file}")
        return False
    else:
        print(f"\n✅ Model structure validation passed!")
        return True


def estimate_model_size(model_path):
    """Estimate the total size of model files."""
    model_path = Path(model_path)
    
    if not model_path.exists():
        return 0
    
    total_size = 0
    file_count = 0
    
    for file_path in model_path.rglob("*"):
        if file_path.is_file():
            total_size += file_path.stat().st_size
            file_count += 1
    
    size_gb = total_size / (1024 ** 3)
    print(f"📊 Model directory statistics:")
    print(f"   Total files: {file_count}")
    print(f"   Total size: {size_gb:.2f} GB")
    
    return total_size


def create_model_info(model_path, output_file="model_info.json"):
    """Create a JSON file with model information."""
    import json
    from datetime import datetime
    
    model_path = Path(model_path)
    
    info = {
        "model_path": str(model_path.absolute()),
        "validation_passed": check_model_structure(model_path),
        "total_size_bytes": estimate_model_size(model_path),
        "created_at": datetime.now().isoformat(),
        "files": []
    }
    
    if model_path.exists():
        for file_path in model_path.iterdir():
            if file_path.is_file():
                info["files"].append({
                    "name": file_path.name,
                    "size_bytes": file_path.stat().st_size,
                    "size_mb": file_path.stat().st_size / (1024 * 1024)
                })
    
    output_path = model_path / output_file
    with open(output_path, 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"📄 Model info saved to: {output_path}")
    return info


def main():
    parser = argparse.ArgumentParser(description="Model download and validation utility")
    parser.add_argument(
        "model_path",
        type=str,
        help="Path to the model directory"
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate existing model, don't download"
    )
    parser.add_argument(
        "--create-info",
        action="store_true",
        help="Create model info JSON file"
    )
    
    args = parser.parse_args()
    
    print("🏨 Hotel Assistant Model - Download/Validation Utility")
    print("=" * 60)
    
    model_path = Path(args.model_path)
    
    if args.validate_only:
        # Just validate the existing model
        if not model_path.exists():
            print(f"❌ Model directory does not exist: {model_path}")
            sys.exit(1)
        
        is_valid = check_model_structure(model_path)
        estimate_model_size(model_path)
        
        if args.create_info:
            create_model_info(model_path)
        
        sys.exit(0 if is_valid else 1)
    
    else:
        # Download instructions (since actual download depends on source)
        print("📥 Model Download Instructions:")
        print()
        print("This script validates model structure but doesn't download models.")
        print("To get your fine-tuned model:")
        print()
        print("1. If you trained with LlamaFactory:")
        print("   - Export your model using LlamaFactory's export functionality")
        print("   - Copy the exported model to the specified path")
        print()
        print("2. If you have a Hugging Face model:")
        print("   - Use: git lfs clone <model-repo-url> <model-path>")
        print("   - Or: huggingface-cli download <model-name> --local-dir <model-path>")
        print()
        print("3. If you have local model files:")
        print("   - Ensure all required files are in the model directory")
        print("   - Run with --validate-only to check structure")
        print()
        print(f"Target directory: {model_path.absolute()}")
        
        # Create directory if it doesn't exist
        if not model_path.exists():
            create_dir = input("Create model directory? (y/n): ").strip().lower()
            if create_dir == 'y':
                model_path.mkdir(parents=True, exist_ok=True)
                print(f"✅ Created directory: {model_path}")
            else:
                print("❌ Directory not created")
                sys.exit(1)


if __name__ == "__main__":
    main()