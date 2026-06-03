from setuptools import setup, find_packages

setup(
    name="amd-inference-bench",
    version="0.1.0",
    description="AI inference benchmark tool for AMD ROCm GPUs",
    author="adul69",
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
    ],
    entry_points={
        "console_scripts": [
            "amd-bench=bench:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
    ],
)
