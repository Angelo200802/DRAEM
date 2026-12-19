import torch
from data_loader import MVTecDRAEMTrainDataset
from torch.utils.data import DataLoader
from torch import optim
import mlflow
from mlflow_visualizer import MLflowVisualizer, setup_mlflow
from model_unet import RECONSTRUCTIVE_NETWORKS, get_reconstructive_network, DiscriminativeSubNetwork
from loss import FocalLoss, SSIM
import json
import os
import time

# Epochs between two logs of the losses and of the images (only with --visualize)
LOG_EVERY = 10
LOG_IMAGES_EVERY = 100

def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)

def train_on_device(obj_names, args):

    if not os.path.exists(args.checkpoint_path):
        os.makedirs(args.checkpoint_path)

    setup_mlflow(args.log_path)

    for obj_name in obj_names:
        run_name = 'DRAEM_test_'+str(args.model_name)+"_"+obj_name+'_'

        visualizer = MLflowVisualizer()

        model = get_reconstructive_network(args.reconstructive)
        model.cuda()
        model.apply(weights_init)

        model_seg = DiscriminativeSubNetwork(in_channels=6, out_channels=2)
        model_seg.cuda()
        model_seg.apply(weights_init)

        optimizer = torch.optim.Adam([
                                      {"params": model.parameters(), "lr": args.lr},
                                      {"params": model_seg.parameters(), "lr": args.lr}])

        scheduler = optim.lr_scheduler.MultiStepLR(optimizer,[args.epochs*0.8,args.epochs*0.9],gamma=0.2, last_epoch=-1)

        loss_l2 = torch.nn.modules.loss.MSELoss()
        loss_ssim = SSIM()
        loss_focal = FocalLoss()

        dataset = MVTecDRAEMTrainDataset(args.data_path + obj_name + "/train/good/", args.anomaly_source_path, resize_shape=[256, 256])

        dataloader = DataLoader(dataset, batch_size=args.bs,
                                shuffle=True, num_workers=4)

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({"class": obj_name, "epochs": args.epochs, "lr": args.lr, "bs": args.bs,
                               "reconstructive": args.reconstructive})

            train_time = 0.0
            for epoch in range(args.epochs):
                print("Epoch: "+str(epoch))
                epoch_start = time.perf_counter()
                epoch_losses = {"l2_loss": 0.0, "ssim_loss": 0.0, "segment_loss": 0.0}
                for i_batch, sample_batched in enumerate(dataloader):
                    gray_batch = sample_batched["image"].cuda()
                    aug_gray_batch = sample_batched["augmented_image"].cuda()
                    anomaly_mask = sample_batched["anomaly_mask"].cuda()

                    gray_rec = model(aug_gray_batch)
                    joined_in = torch.cat((gray_rec, aug_gray_batch), dim=1)

                    out_mask = model_seg(joined_in)
                    out_mask_sm = torch.softmax(out_mask, dim=1)

                    l2_loss = loss_l2(gray_rec,gray_batch)
                    ssim_loss = loss_ssim(gray_rec, gray_batch)

                    segment_loss = loss_focal(out_mask_sm, anomaly_mask)
                    loss = l2_loss + ssim_loss + segment_loss

                    optimizer.zero_grad()

                    loss.backward()
                    optimizer.step()

                    epoch_losses["l2_loss"] += l2_loss.detach()
                    epoch_losses["ssim_loss"] += ssim_loss.detach()
                    epoch_losses["segment_loss"] += segment_loss.detach()

                scheduler.step()

                # CUDA calls are asynchronous: wait for them to finish before reading the clock
                torch.cuda.synchronize()
                train_time += time.perf_counter() - epoch_start

                n_epoch = epoch + 1
                if n_epoch % LOG_EVERY == 0 or n_epoch == args.epochs:
                    for loss_name, loss_sum in epoch_losses.items():
                        # Mean over the batches of the epoch
                        visualizer.plot_loss(loss_sum / len(dataloader), n_epoch, loss_name=loss_name)
                if args.visualize and (n_epoch % LOG_IMAGES_EVERY == 0 or n_epoch == args.epochs):
                    # Last batch of the epoch
                    t_mask = out_mask_sm[:, 1:, :, :]
                    visualizer.visualize_image_batch(aug_gray_batch, n_epoch, image_name='batch_augmented')
                    visualizer.visualize_image_batch(gray_batch, n_epoch, image_name='batch_recon_target')
                    visualizer.visualize_image_batch(gray_rec, n_epoch, image_name='batch_recon_out')
                    visualizer.visualize_image_batch(anomaly_mask, n_epoch, image_name='mask_target')
                    visualizer.visualize_image_batch(t_mask, n_epoch, image_name='mask_out')

                torch.save(model.state_dict(), os.path.join(args.checkpoint_path, run_name+".pckl"))
                torch.save(model_seg.state_dict(), os.path.join(args.checkpoint_path, run_name+"_seg.pckl"))
                # Read by test_DRAEM.py
                with open(os.path.join(args.checkpoint_path, run_name+"_train_time.json"), 'w') as file:
                    json.dump({"train_time_s": train_time, "epochs": epoch + 1,
                               "mlflow_run_id": run.info.run_id}, file)

            mlflow.log_metric("train_time_s", train_time)


if __name__=="__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--obj_id', action='store', type=int, required=True)
    parser.add_argument('--bs', action='store', type=int, required=True)
    parser.add_argument('--lr', action='store', type=float, required=True)
    parser.add_argument('--epochs', action='store', type=int, required=True)
    parser.add_argument('--gpu_id', action='store', type=int, default=0, required=False)
    parser.add_argument('--data_path', action='store', type=str, required=True)
    parser.add_argument('--anomaly_source_path', action='store', type=str, required=True)
    parser.add_argument('--checkpoint_path', action='store', type=str, required=True)
    parser.add_argument('--log_path', action='store', type=str, required=True)
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument("--model_name", action='store', type=str, required=True)
    parser.add_argument('--reconstructive', action='store', type=str, required=True, choices=RECONSTRUCTIVE_NETWORKS,
                        help='Reconstructive network to train')

    args = parser.parse_args()

    obj_batch = [['capsule'],
                 ['bottle'],
                 ['carpet'],
                 ['leather'],
                 ['pill'],
                 ['transistor'],
                 ['tile'],
                 ['cable'],
                 ['zipper'],
                 ['toothbrush'],
                 ['metal_nut'],
                 ['hazelnut'],
                 ['screw'],
                 ['grid'],
                 ['wood']
                 ]

    if int(args.obj_id) == -1:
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
        picked_classes = obj_list
    else:
        picked_classes = obj_batch[int(args.obj_id)]

    with torch.cuda.device(args.gpu_id):
        train_on_device(picked_classes, args)

