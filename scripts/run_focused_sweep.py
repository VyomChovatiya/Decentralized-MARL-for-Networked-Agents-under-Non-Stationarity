"""Resume the reduced CPU study using the original frozen training source."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "src.experiments.run_full_sweep",
                    "--continue-original", "--case-range", "1", "63700",
                    "--focused", "--workers", "15", *sys.argv[1:]],
                   cwd=Path(__file__).resolve().parents[1], check=True)
