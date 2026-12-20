"""Opens the MLflow dashboard on a log folder, also when it was created on another machine (e.g. Kaggle)."""
import argparse
import subprocess
import sys
from pathlib import Path

from mlflow_visualizer import relocate_artifacts


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_path', action='store', type=str, default='./logs/')
    parser.add_argument('--port', action='store', type=int, default=5000)
    args = parser.parse_args()

    log_dir = Path(args.log_path).resolve()
    if not (log_dir / "mlflow.db").exists():
        sys.exit("mlflow.db not found in " + str(log_dir))

    db_uri = "sqlite:///" + str(log_dir / "mlflow.db")
    # Needed if the installed MLflow is newer than the one that created the database
    subprocess.run([sys.executable, "-m", "mlflow", "db", "upgrade", db_uri], check=True)
    relocate_artifacts(log_dir)
    try:
        subprocess.run([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", db_uri, "--port", str(args.port)])
    except KeyboardInterrupt:
        pass
