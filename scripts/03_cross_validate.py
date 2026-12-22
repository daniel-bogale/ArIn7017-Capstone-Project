#!/usr/bin/env python3
"""Run cross-validation for the chosen models and save all predictions.

Usage: python scripts/03_cross_validate.py [model ...]   (default: all)
Output: outputs/predictions/<model>.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amsent.experiment import EXPERIMENTS, run_experiment

if __name__ == "__main__":
    for name in sys.argv[1:] or EXPERIMENTS:
        run_experiment(name)
