from pathlib import Path

from setuptools import find_packages, setup

BASE_DIR = Path(__file__).resolve().parent


def parse_requirements(filename: str) -> list[str]:
    req_file = BASE_DIR / filename
    if not req_file.exists():
        return []
    with req_file.open(encoding="utf-8") as f:
        lineiter = (line.strip() for line in f)
        return [line for line in lineiter if line and not line.startswith("#")]


VERSION = "3.0.1"
DESCRIPTION = "Only Train Once (OTO): Automatic One-Shot General DNN Training and Compression Framework"
README = (BASE_DIR / "README.md").read_text(encoding="utf-8")
REQUIREMENTS = parse_requirements("requirements.txt")

setup(
    name="only_train_once",
    version=VERSION,
    description=DESCRIPTION,
    long_description=README,
    long_description_content_type="text/markdown",
    author="Tianyi Chen",
    author_email="tiachen@microsoft.com",
    license="MIT",
    packages=find_packages(),
    include_package_data=True,
    install_requires=REQUIREMENTS,
    python_requires=">=3.9",
    url="https://github.com/tianyic/only_train_once",
    keywords="automatic, one-shot, structure pruning, sparse optimization",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
    ],
)
