from setuptools import setup, find_packages

setup(
    name="purnet-real",
    version="1.0.0",
    description="PUR-Net: Physics-Unrolling Reservoir Network - 基于郝现河4区块真实数据的油藏历史拟合模型",
    author="Research Team",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "openpyxl>=3.1.0",
        "matplotlib>=3.7.0",
        "scipy>=1.10.0",
        "tqdm>=4.65.0",
    ],
    python_requires=">=3.8",
)