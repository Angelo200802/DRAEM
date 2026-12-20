import sqlite3
from pathlib import Path

import mlflow
import torchvision

EXPERIMENT_NAME = "DRAEM"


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


def setup_mlflow(log_path):
    # Save everything in log_path, so that the folder can be downloaded and opened on another machine
    log_dir = Path(log_path).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + str(log_dir / "mlflow.db"))

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(log_dir / "mlartifacts").as_uri())
    elif experiment.artifact_location != (log_dir / "mlartifacts").as_uri():
        # The folder was moved, e.g. to continue with the logs of a previous session
        relocate_artifacts(log_dir)
    mlflow.set_experiment(EXPERIMENT_NAME)


class MLflowVisualizer():
    # Logs to the active MLflow run

    def visualize_image_batch(self,image_batch,epoch,image_name='Image_batch'):
        grid = torchvision.utils.make_grid(image_batch.detach())
        grid = (grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        mlflow.log_image(grid, key=image_name, step=epoch, synchronous=True)

    def plot_loss(self, loss_val, epoch, loss_name='loss'):
        mlflow.log_metric(loss_name, loss_val.item(), step=epoch)
