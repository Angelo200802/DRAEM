# DRAEM

PyTorch implementation of [DRAEM](https://openaccess.thecvf.com/content/ICCV2021/papers/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.pdf) - ICCV2021:

```
@InProceedings{Zavrtanik_2021_ICCV,
    author    = {Zavrtanik, Vitjan and Kristan, Matej and Skocaj, Danijel},
    title     = {DRAEM - A Discriminatively Trained Reconstruction Embedding for Surface Anomaly Detection},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2021},
    pages     = {8330-8339}
}
```
## Datasets
To train on the MVtec Anomaly Detection dataset [download](https://www.mvtec.com/company/research/datasets/mvtec-ad)
the data and extract it. The [Describable Textures dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/) was used as the anomaly source 
image set in most of the experiments in the paper. You can run the **download_dataset.sh** script from the project directory
to download the MVTec and the DTD datasets to the **datasets** folder in the project directory:
```
./scripts/download_dataset.sh
```


## Training
Pass the folder containing the training dataset to the **train_DRAEM.py** script as the --data_path argument and the
folder locating the anomaly source images as the --anomaly_source_path argument. 
The training script also requires the batch size (--bs), learning rate (--lr), epochs (--epochs), path to store checkpoints
(--checkpoint_path) and path to store the MLflow logs (--log_path). The checkpoint files are named
**DRAEM_test_<model_name>**, which is the --base_model_name to use for testing. Add --visualize to also log images during training.

The reconstructive network is selected with --reconstructive, both in training and in testing: **basewidth32** or **basewidth64**.
The options are defined in **get_reconstructive_network** in **model_unet.py**.
Example:

```
python train_DRAEM.py --gpu_id 0 --obj_id -1 --lr 0.0001 --bs 8 --epochs 700 --data_path ./datasets/mvtec/ --anomaly_source_path ./datasets/dtd/images/ --checkpoint_path ./checkpoints/ --log_path ./logs/ --model_name "0.0001_700_bs8_rec32" --reconstructive basewidth32
```

The conda environement used in the project is decsribed in **requirements.txt**.

## Pretrained models
Pretrained DRAEM models for each class of the MVTec anomaly detection dataset are available [here](https://drive.google.com/uc?id=1eOE8wXNihjsiDvDANHFbg_mQkLesDrs1).
To download the pretrained models directly see **./scripts/download_pretrained.sh**. They use a reconstructive network with base width
128, which is not among the current options of --reconstructive: it has to be added to test them.

The pretrained models achieve a 98.1 image-level ROC AUC, 97.5 pixel-wise ROC AUC and a 68.9 pixel-wise AP.


## Evaluating
The test script requires the --gpu_id arguments, the name of the checkpoint files (--base_model_name) for trained models, the 
location of the MVTec anomaly detection dataset (--data_path) and the folder where the checkpoint files are located (--checkpoint_path)
and can be run with:

```
python test_DRAEM.py --gpu_id 0 --base_model_name "DRAEM_test_0.0001_700_bs8_rec32" --reconstructive basewidth32 --data_path ./datasets/mvtec/ --checkpoint_path ./checkpoints/
```

All the classes are tested by default. To test a single one, add --obj_id with the same id used for training:

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| capsule | bottle | carpet | leather | pill | transistor | tile | cable | zipper | toothbrush | metal_nut | hazelnut | screw | grid | wood |

The script saves the results to **./outputs/<base_model_name>_metrics.json**. The keys are the object classes, plus **mean**
with the mean over the classes in the file. Testing a class again replaces only its results. Each one contains:

| Key | Description |
| --- | --- |
| image_auroc, image_ap | Image-level AUROC and Average Precision |
| pixel_auroc, pixel_ap | Pixel-level AUROC and Average Precision |
| num_parameters, model_size_mb | Parameters and size in memory of the two networks together (1 MB = 1024^2 bytes) |
| train_time_s | Training time in seconds, augmentation included. The initial loading of the images in memory and the checkpoint saving are excluded |
| inference_time_ms_per_image | Mean inference time per image (batch size 1), data loading excluded |

The training time is measured by **train_DRAEM.py** and stored next to the checkpoints in a **_train_time.json** file. It is
null for models trained without it, such as the pretrained ones.

## Experiment tracking
Training and testing are tracked with [MLflow](https://mlflow.org/), in the **DRAEM** experiment. There is one run per object class, with:
- the parameters: class, epochs, lr, bs and reconstructive;
- the training losses (mean over the epoch), every 10 epochs and at the last one;
- with --visualize, the images of the last batch of the epoch, every 100 epochs and at the last one;
- the results of **test_DRAEM.py**, which are added to the run of the training. If that run is not found in --log_path
  (default ./logs/, use the same folder as in training), they go to a new run.

Everything is saved in the --log_path folder. To open the dashboard on http://localhost:5000:
```
python mlflow_dashboard.py --log_path ./logs/
```

### Training on Kaggle
Use `--log_path /kaggle/working/logs/` for both training and testing, then create an archive in the last cell of the notebook:
```
!cd /kaggle/working && zip -qr logs.zip logs
```
Download **logs.zip** from the notebook output, extract it and run the command above on the extracted folder. The MLflow version
installed locally must not be older than the one on Kaggle.

Every new session starts with an empty **/kaggle/working**. To add the new runs to the previous ones, copy the **logs** folder of the
previous session to **/kaggle/working/logs** before training.
