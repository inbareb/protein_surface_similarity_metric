from setuptools import setup, find_packages

setup(
    name="protein-surface-similarity",
    version="1.3.0",
    description="Multi-component protein surface similarity scoring pipeline",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "biopython>=1.80",
        "freesasa>=2.1.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "click>=8.1.0",
    ],
    entry_points={
        "console_scripts": [
            "pss=surface_similarity.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.csv"],
    },
)
