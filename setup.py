"""
Setup script for Hotel Assistant Model package.
"""

from setuptools import setup, find_packages
import os

# Read README for long description
def read_readme():
    readme_path = os.path.join(os.path.dirname(__file__), "README.md")
    if os.path.exists(readme_path):
        with open(readme_path, "r", encoding="utf-8") as f:
            return f.read()
    return "A fine-tuned language model for hotel recommendation and booking assistance."

# Read requirements
def read_requirements():
    req_path = os.path.join(os.path.dirname(__file__), "requirements.txt")
    if os.path.exists(req_path):
        with open(req_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        # Filter out comments and empty lines
        requirements = []
        for line in lines:
            line = line.strip()
            if line and not line.startswith("#"):
                requirements.append(line)
        return requirements
    return []

setup(
    name="hotel-assistant-model",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A fine-tuned Qwen3 model for hotel recommendation and booking assistance",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/hotel-assistant-model",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "isort>=5.10.0",
        ],
        "api": [
            "fastapi>=0.100.0",
            "uvicorn>=0.20.0",
        ],
        "web": [
            "gradio>=3.0.0",
        ],
        "performance": [
            "vllm>=0.2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "hotel-assistant-test=hotel_assistant.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "hotel_assistant": ["*.json", "*.yaml", "*.yml"],
    },
    keywords=[
        "hotel", "recommendation", "nlp", "transformer", 
        "language-model", "qwen", "fine-tuning", "booking"
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/hotel-assistant-model/issues",
        "Source": "https://github.com/yourusername/hotel-assistant-model",
        "Documentation": "https://github.com/yourusername/hotel-assistant-model/tree/main/docs",
    },
)