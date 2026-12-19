"""Opens the MLflow dashboard on a log folder, also when it was created on another machine (e.g. Kaggle)."""
import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path


def relocate_artifacts(log_dir):
    # MLflow stores absolute artifact paths: make them point to the current position of the folder
    artifact_root = (log_dir / "mlartifacts").as_uri()
    connection = sqlite3.connect(log_dir / "mlflow.db")
    with connection:
        for table, key, column in [("experiments", "experiment_id", "artifact_location"),
                                   ("runs", "run_uuid", "artifact_uri")]:
            for row_id, uri in connection.execute(f"SELECT {key}, {column} FROM {table}").fetchall():
                if uri and "/mlartifacts" in uri:
                    new_uri = artifact_root + uri.rpartition("/mlartifacts")[2]
                    connection.execute(f"UPDATE {table} SET {column} = ? WHERE {key} = ?", (new_uri, row_id))
    connection.close()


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
