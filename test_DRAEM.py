import torch
import torch.nn.functional as F
from data_loader import MVTecDRAEMTestDataset
from torch.utils.data import DataLoader
import mlflow
from mlflow.exceptions import MlflowException
from mlflow_visualizer import setup_mlflow
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from model_unet import RECONSTRUCTIVE_NETWORKS, get_reconstructive_network, DiscriminativeSubNetwork
import json
import os
import time

def count_parameters(*models):
    return sum(p.numel() for m in models for p in m.parameters())


def model_size_mb(*models):
    # Memory taken by parameters and buffers (e.g. BatchNorm statistics), 1 MB = 1024^2 bytes
    size = sum(t.numel() * t.element_size() for m in models for t in m.state_dict().values())
    return size / 1024 ** 2


def load_train_info(checkpoint_path, run_name):
    # Written by train_DRAEM.py. Not available for models trained without it, e.g. the pretrained ones.
    info_path = os.path.join(checkpoint_path, run_name+"_train_time.json")
    if not os.path.exists(info_path):
        print("Training info not found: " + info_path)
        return {}
    with open(info_path) as file:
        return json.load(file)


def log_results_to_mlflow(obj_results, obj_name, base_model_name, reconstructive, run_id):
    # Add the results to the training run, or to a new run if the training one is not available
    try:
        if run_id is not None:
            mlflow.get_run(run_id)
    except MlflowException:
        print("MLflow training run not found: " + run_id)
        run_id = None
    if run_id is None:
        with mlflow.start_run(run_name=base_model_name+"_"+obj_name+"_test") as run:
            mlflow.log_params({"class": obj_name, "base_model_name": base_model_name,
                               "reconstructive": reconstructive})
        run_id = run.info.run_id
    mlflow.log_metrics({k: v for k, v in obj_results.items() if v is not None}, run_id=run_id)


def predict(model, model_seg, gray_batch):
    with torch.no_grad():
        gray_rec = model(gray_batch)
        joined_in = torch.cat((gray_rec, gray_batch), dim=1)
        out_mask_sm = torch.softmax(model_seg(joined_in), dim=1)
        out_mask_averaged = torch.nn.functional.avg_pool2d(out_mask_sm[: ,1: ,: ,:], 21, stride=1,
                                                           padding=21 // 2)
    return gray_rec, out_mask_sm, out_mask_averaged


def save_results(results, base_model_name):
    if not os.path.exists('./outputs/'):
        os.makedirs('./outputs/')
    json_path = os.path.join('./outputs/', base_model_name+"_metrics.json")

    # Keep the classes tested in previous executions, so that they can be tested one at a time
    if os.path.exists(json_path):
        with open(json_path) as file:
            results = {**json.load(file), **results}
        results.pop("mean", None)

    # One entry per object class, plus a "mean" entry with the mean over the classes
    mean = {}
    for metric in next(iter(results.values())):
        values = [r[metric] for r in results.values() if r[metric] is not None]
        mean[metric] = sum(values) / len(values) if values else None

    with open(json_path, 'w') as file:
        json.dump({**results, "mean": mean}, file, indent=4)
    print("Results saved to " + json_path)


def test(obj_names, mvtec_path, checkpoint_path, base_model_name, reconstructive):
    obj_ap_pixel_list = []
    obj_auroc_pixel_list = []
    obj_ap_image_list = []
    obj_auroc_image_list = []
    results = {}
    for obj_name in obj_names:
        img_dim = 256
        run_name = base_model_name+"_"+obj_name+'_'

        model = get_reconstructive_network(reconstructive)
        model.load_state_dict(torch.load(os.path.join(checkpoint_path,run_name+".pckl"), map_location='cuda:0'))
        model.cuda()
        model.eval()

        model_seg = DiscriminativeSubNetwork(in_channels=6, out_channels=2)
        model_seg.load_state_dict(torch.load(os.path.join(checkpoint_path, run_name+"_seg.pckl"), map_location='cuda:0'))
        model_seg.cuda()
        model_seg.eval()

        dataset = MVTecDRAEMTestDataset(mvtec_path + obj_name + "/test/", resize_shape=[img_dim, img_dim])
        dataloader = DataLoader(dataset, batch_size=1,
                                shuffle=False, num_workers=0)

        total_pixel_scores = np.zeros((img_dim * img_dim * len(dataset)))
        total_gt_pixel_scores = np.zeros((img_dim * img_dim * len(dataset)))
        mask_cnt = 0

        anomaly_score_gt = []
        anomaly_score_prediction = []

        display_images = torch.zeros((16 ,3 ,256 ,256)).cuda()
        display_gt_images = torch.zeros((16 ,3 ,256 ,256)).cuda()
        display_out_masks = torch.zeros((16 ,1 ,256 ,256)).cuda()
        display_in_masks = torch.zeros((16 ,1 ,256 ,256)).cuda()
        cnt_display = 0
        display_indices = np.random.randint(len(dataloader), size=(16,))


        # Warm-up, so that the CUDA initialization does not affect the measured times
        for _ in range(5):
            predict(model, model_seg, torch.zeros((1, 3, img_dim, img_dim)).cuda())
        inference_time = 0.0

        for i_batch, sample_batched in enumerate(dataloader):

            gray_batch = sample_batched["image"].cuda()

            is_normal = sample_batched["has_anomaly"].detach().numpy()[0 ,0]
            anomaly_score_gt.append(is_normal)
            true_mask = sample_batched["mask"]
            true_mask_cv = true_mask.detach().numpy()[0, :, :, :].transpose((1, 2, 0))

            # CUDA calls are asynchronous: wait for them to finish before reading the clock
            torch.cuda.synchronize()
            start_time = time.perf_counter()
            gray_rec, out_mask_sm, out_mask_averaged = predict(model, model_seg, gray_batch)
            torch.cuda.synchronize()
            inference_time += time.perf_counter() - start_time

            if i_batch in display_indices:
                t_mask = out_mask_sm[:, 1:, :, :]
                display_images[cnt_display] = gray_rec[0]
                display_gt_images[cnt_display] = gray_batch[0]
                display_out_masks[cnt_display] = t_mask[0]
                display_in_masks[cnt_display] = true_mask[0]
                cnt_display += 1


            out_mask_cv = out_mask_sm[0 ,1 ,: ,:].detach().cpu().numpy()

            image_score = np.max(out_mask_averaged.cpu().numpy())

            anomaly_score_prediction.append(image_score)

            flat_true_mask = true_mask_cv.flatten()
            flat_out_mask = out_mask_cv.flatten()
            total_pixel_scores[mask_cnt * img_dim * img_dim:(mask_cnt + 1) * img_dim * img_dim] = flat_out_mask
            total_gt_pixel_scores[mask_cnt * img_dim * img_dim:(mask_cnt + 1) * img_dim * img_dim] = flat_true_mask
            mask_cnt += 1

        anomaly_score_prediction = np.array(anomaly_score_prediction)
        anomaly_score_gt = np.array(anomaly_score_gt)
        auroc = roc_auc_score(anomaly_score_gt, anomaly_score_prediction)
        ap = average_precision_score(anomaly_score_gt, anomaly_score_prediction)

        total_gt_pixel_scores = total_gt_pixel_scores.astype(np.uint8)
        total_gt_pixel_scores = total_gt_pixel_scores[:img_dim * img_dim * mask_cnt]
        total_pixel_scores = total_pixel_scores[:img_dim * img_dim * mask_cnt]
        auroc_pixel = roc_auc_score(total_gt_pixel_scores, total_pixel_scores)
        ap_pixel = average_precision_score(total_gt_pixel_scores, total_pixel_scores)
        obj_ap_pixel_list.append(ap_pixel)
        obj_auroc_pixel_list.append(auroc_pixel)
        obj_auroc_image_list.append(auroc)
        obj_ap_image_list.append(ap)
        train_info = load_train_info(checkpoint_path, run_name)
        results[obj_name] = {
            "image_auroc": auroc,
            "image_ap": ap,
            "pixel_auroc": auroc_pixel,
            "pixel_ap": ap_pixel,
            "num_parameters": count_parameters(model, model_seg),
            "model_size_mb": model_size_mb(model, model_seg),
            "train_time_s": train_info.get("train_time_s"),
            "inference_time_ms_per_image": inference_time / len(dataset) * 1000,
        }
        log_results_to_mlflow(results[obj_name], obj_name, base_model_name, reconstructive, train_info.get("mlflow_run_id"))
        print(obj_name)
        print("AUC Image:  " +str(auroc))
        print("AP Image:  " +str(ap))
        print("AUC Pixel:  " +str(auroc_pixel))
        print("AP Pixel:  " +str(ap_pixel))
        print("==============================")

    print(run_name)
    print("AUC Image mean:  " + str(np.mean(obj_auroc_image_list)))
    print("AP Image mean:  " + str(np.mean(obj_ap_image_list)))
    print("AUC Pixel mean:  " + str(np.mean(obj_auroc_pixel_list)))
    print("AP Pixel mean:  " + str(np.mean(obj_ap_pixel_list)))

    save_results(results, base_model_name)

if __name__=="__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', action='store', type=int, required=True)
    parser.add_argument('--obj_id', action='store', type=int, default=-1, choices=range(-1, 15), metavar='OBJ_ID',
                        help='Class to test, with the same ids as train_DRAEM.py (0-14). -1 tests all the classes')
    parser.add_argument('--base_model_name', action='store', type=str, required=True)
    parser.add_argument('--reconstructive', action='store', type=str, required=True, choices=RECONSTRUCTIVE_NETWORKS,
                        help='Reconstructive network used in training')
    parser.add_argument('--data_path', action='store', type=str, required=True)
    parser.add_argument('--checkpoint_path', action='store', type=str, required=True)
    parser.add_argument('--log_path', action='store', type=str, default='./logs/')

    args = parser.parse_args()

    obj_list = ['capsule',
                 'bottle',
                 'carpet',
                 'leather',
                 'pill',
                 'transistor',
                 'tile',
                 'cable',
                 'zipper',
                 'toothbrush',
                 'metal_nut',
                 'hazelnut',
                 'screw',
                 'grid',
                 'wood'
                 ]

    picked_classes = obj_list if args.obj_id == -1 else [obj_list[args.obj_id]]

    setup_mlflow(args.log_path)
    with torch.cuda.device(args.gpu_id):
        test(picked_classes, args.data_path, args.checkpoint_path, args.base_model_name, args.reconstructive)
