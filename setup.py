import os
from setuptools import setup, find_packages


def collect_web_files():
    data_files = []
    for root, _, files in os.walk("web"):
        if files:
            target = os.path.join("share", "saber", root)
            data_files.append((target, [os.path.join(root, f) for f in files]))
    return data_files


setup(
    name="saber-ai",
    version="0.2.0",
    description="SABER — Specialist Agent-Based Expert Reasoning",
    py_modules=["app", "chat", "saber_app"],
    packages=find_packages(include=["saber*"]),
    include_package_data=True,
    data_files=collect_web_files(),
    entry_points={
        "console_scripts": [
            "saber=saber_app:main",
            "saber-web=app:main",
            "saber-cli=chat:main",
        ]
    },
    python_requires=">=3.9",
)
