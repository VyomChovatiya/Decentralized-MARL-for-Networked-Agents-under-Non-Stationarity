import json
from pathlib import Path
import sys
import torch
from src.experiments.run_experiment import run_single_experiment

if __name__ == "__main__":
    torch.set_num_threads(1)
    path = Path(sys.argv[1])
    config = json.loads((path / "request.json").read_text())
    run_single_experiment(**config, output_dir=str(path))
