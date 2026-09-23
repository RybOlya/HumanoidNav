"""Setup for humanoidnav_tasks – G1 room navigation tasks."""
from setuptools import find_packages, setup

setup(
    name="humanoidnav-tasks",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "isaaclab",
        "isaaclab-tasks",
    ],
    python_requires=">=3.12",
)
