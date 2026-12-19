from pathlib import Path

import mlflow
import torchvision

EXPERIMENT_NAME = "DRAEM"


def setup_mlflow(log_path):
    # Save everything in log_path, so that the folder can be downloaded and opened on another machine
    log_dir = Path(log_path).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + str(log_dir / "mlflow.db"))

    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(log_dir / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


class MLflowVisualizer():
    # Logs to the active MLflow run

    def visualize_image_batch(self,image_batch,epoch,image_name='Image_batch'):
        grid = torchvision.utils.make_grid(image_batch.detach())
        grid = (grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        mlflow.log_image(grid, key=image_name, step=epoch, synchronous=True)

    def plot_loss(self, loss_val, epoch, loss_name='loss'):
        mlflow.log_metric(loss_name, loss_val.item(), step=epoch)
