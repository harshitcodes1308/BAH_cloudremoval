"""CloudClear package setup."""
from setuptools import setup, find_packages
from pathlib import Path

here = Path(__file__).parent
long_description = ""
readme = here / "README.md"
if readme.exists():
    long_description = readme.read_text(encoding="utf-8")

setup(
    name="cloudclear",
    version="1.0.0",
    description="Generative AI cloud removal for LISS-IV satellite imagery (CloudFormer / FFC inpainting)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="CloudClear Team",
    license="MIT",
    packages=find_packages(include=["cloudclear", "cloudclear.*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pillow>=10.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "full": [
            "torch>=2.1.0",
            "torchvision>=0.16.0",
            "rasterio>=1.3.0",
            "opencv-python>=4.8.0",
            "scikit-image>=0.21.0",
            "albumentations>=1.3.0",
            "h5py>=3.9.0",
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
            "gradio>=4.0.0",
            "scipy>=1.11.0",
            "lpips>=0.1.4",
            "kornia>=0.7.0",
            "einops>=0.7.0",
            "click>=8.1.0",
            "rich>=13.0.0",
            "wandb>=0.15.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "cloudclear-train=scripts.train:train",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Image Processing",
    ],
)
