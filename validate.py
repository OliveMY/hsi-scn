import math
import os
import cv2
from typing import Iterable, Tuple, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter
import torchmetrics.functional as tmf
import torchmetrics.functional.image as tmfi
from config import get_default_config, reset_some_value
from data import get_valid_load
from model import build_model
from yacs.config import CfgNode as CN
import tqdm
import argparse
import matplotlib.pyplot as plt
import matplotlib as mpl
import warnings
from utils import infer_model_by_patchPG
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser("Validation script")
    parser.add_argument("--cfg", type=str, default=None)
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Saving directory of the output NPY files.",
    )
    parser.add_argument(
        "--saveerr",
        type=str,
        default=None,
        help="Saving directory of the histo/coor images.",
    )
    parser.add_argument(
        "--dataset", type=str, default=None, help="The validation dataset to be loaded"
    )

    parser.add_argument(
        "-d", "--dataset_root", type=str, default=None, help="Root directory of the dataset (overrides the config)"
    )
    parser.add_argument("--load", type=str)
    args = parser.parse_args()
    return args


def unnormalize_hs(hs_tensor, hs_mean, hs_std):
    """_summary_

    Args:
        hs_mean (_type_): _description_
        hs_std (_type_): _description_
    """
    n_channel = hs_tensor.shape[1]
    hs_mean = (
        torch.from_numpy(
            np.array(hs_mean).astype(np.float32).reshape(1, n_channel, 1, 1)
        ).to(hs_tensor.device)
        if isinstance(hs_mean, Iterable)
        else hs_mean
    )

    hs_std = (
        torch.from_numpy(
            np.array(hs_std).astype(np.float32).reshape(1, n_channel, 1, 1)
        ).to(hs_tensor.device)
        if isinstance(hs_std, Iterable)
        else hs_std
    )

    out = hs_tensor * hs_std + hs_mean
    out = torch.clamp(out, 0.0, 1.0)
    return out


def draw_histogram_err(arr_list: List[np.ndarray], save_path: str = None):
    arr_all = np.concatenate([a.reshape(-1) for a in arr_list])
    figure = plt.figure()
    plt.hist(arr_all, bins=1000)
    plt.savefig(save_path)
    # img = figure_to_image(figure, close=True)
    # if save_path is not None:
    #     img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    #     cv2.imwrite(save_path, img_bgr)
    return None


def draw_scatter_point(hs_err_list, feat_err_list, save_path):
    arr_err_all = np.concatenate([a.reshape(-1) for a in hs_err_list])
    arr_feat_all = np.concatenate([a.reshape(-1) for a in feat_err_list])

    # compute the cov
    pd_efr = pd.Series(arr_feat_all)
    pd_ehr = pd.Series(arr_err_all)
    for met in ['kendall', 'spearman', 'pearson']:
        coor = pd_efr.corr(pd_ehr, method=met)
        print(met, ' CORR: ', coor)

    assert len(arr_err_all) == len(arr_feat_all)

    fig = plt.figure()
    ax = plt.axes()
    plt.hist2d(
        arr_err_all,
        arr_feat_all,
        bins=50,
        cmin=0,
        cmap="jet",
        # norm=mpl.colors.LogNorm(),
        range=((0, 0.2), (0.0, 0.08))
    )

    # sctt = ax.scatter(arr_err_all, arr_feat_all, cmap='jet')
    fontdict={'family' : 'CMU Serif', 'size'   : 14}
    ax.set_xlabel("HSI Reconstruction RMSE", fontdict=fontdict)
    ax.set_ylabel("Uncertainty Score", fontdict=fontdict)
    # ax.set_xlim(0, 1)
    # ax.set_ylim(0, 1)

    plt.colorbar(ax=ax, shrink=0.5, aspect=10)
    plt.savefig(save_path)
    # img = figure_to_image(fig, close=True)
    # if save_path is not None:
    #     img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    #     cv2.imwrite(save_path, img_bgr)
    img = None
    return img

def _visualize_efrehr(in_tensor, norm_factor_max = 0.2):
    assert isinstance(in_tensor, np.ndarray)
    in_tensor = np.clip(in_tensor, 0, norm_factor_max) / norm_factor_max # cut out the big values, does not count
    in_tensor = np.clip(in_tensor * 255, 0, 255).astype(np.uint8)
    in_color = cv2.applyColorMap(in_tensor, cv2.COLORMAP_JET).astype(np.float32) / 255.0
    # in_color = (in_tensor > 0.1).astype(np.float32)
    in_color = cv2.cvtColor(in_color, cv2.COLOR_BGR2RGB)
    return in_color

@torch.no_grad()
def validate_model(
    cfg: CN,
    model: nn.Module,
    data_loader: DataLoader,
    writer: SummaryWriter = None,
    global_step: int = 0,
    pad: Tuple[int] = (0, 0),
    save_dir: str = None,
    save_err_img: str = None,
    save_vis_img: str = None,
):
    if save_dir is not None:  # stands for save function
        os.makedirs(save_dir, exist_ok=True)
    if save_err_img is not None:
        os.makedirs(save_err_img, exist_ok=True)
    # Hate the warnings from torchmetrics
    warnings.filterwarnings("ignore", category=FutureWarning)
    model.eval()
    function_dict = {
        "mrae": tmf.mean_absolute_percentage_error,
        "sam": tmfi.spectral_angle_mapper,
        "psnr": tmfi.peak_signal_noise_ratio,
        "ssim": tmf.structural_similarity_index_measure,
        "uiqi": tmfi.universal_image_quality_index,
        "ergas": tmfi.error_relative_global_dimensionless_synthesis,
        # "mse": tmf.mean_squared_error,
        # "mean_nonzero": mean_non_zero_attn,
        # "mean_nonzero": mean_non_zero_attn,
    }

    record_idx = (13, 19, 17)

    use_padding = np.any(np.array(pad) > 0) and len(pad) == 4
    adapt_padding = np.all(np.array(pad) < 0) and len(pad) == 4
    result_dict = {}
    for key in function_dict.keys():
        result_dict[key] = list()
    result_dict['mean_us'] = list()
    result_dict['area_us'] = list()

    print("=========Validating=========")
    save_count = 0
    vad_count = 0
    valid_record = None

    error_feat_list = []
    error_hsi_list = []

    for hs_tensor, rgb_tensor, *mask_tensor_list in tqdm.tqdm(data_loader):
        hs_tensor = hs_tensor.cuda()
        rgb_tensor = rgb_tensor.cuda()
        # print(rgb_tensor.shape)
        if len(mask_tensor_list) > 0:
            mask_tensor = mask_tensor_list[0].cuda()
        else:
            mask_tensor = None

        if use_padding:
            rgb_tensor = torch.nn.functional.pad(rgb_tensor, pad, "constant", 0.0)
            # print(rgb_tensor.shape)
        elif adapt_padding:
            h_r, w_r = rgb_tensor.shape[2:4]
            h_p, w_p = [math.ceil(dim / 16.0) * 16 - dim for dim in (h_r, w_r)]
            pad = [w_p // 2, (w_p - w_p // 2), h_p // 2, (h_p - h_p // 2)]
            rgb_tensor = torch.nn.functional.pad(rgb_tensor, pad, "constant", 0.0)

        if cfg.VALIDATE_PATCH > 0:
            hs_pred = infer_model_by_patchPG(model, rgb_tensor, cfg.VALIDATE_PATCH)
        else:
            hs_pred = model(rgb_tensor)

        if type(hs_pred) in (list, tuple):
            hs_pred, err_feat = hs_pred
        else:
            err_feat = None

        if use_padding or adapt_padding:
            h_, w_ = hs_pred.shape[2], hs_pred.shape[3]
            hs_pred = hs_pred[:, :, pad[2] : (h_ - pad[3]), pad[0] : (w_ - pad[1])]
            if err_feat is not None:
                err_feat = err_feat[
                    :, :, pad[2] : (h_ - pad[3]), pad[0] : (w_ - pad[1])
                ]
            rgb_tensor = rgb_tensor[
                :, :, pad[2] : (h_ - pad[3]), pad[0] : (w_ - pad[1])
            ]

        # before unnormalize
        if save_err_img is not None and vad_count in record_idx:
            if err_feat is not None:
                err_norm_2 = torch.linalg.norm(err_feat, ord=2, dim=1, keepdim=True)
                error_feat_list.append(err_norm_2.detach().cpu().numpy())
            err_hs = torch.linalg.norm(hs_tensor - hs_pred, ord=2, dim=1, keepdim=True)
            error_hsi_list.append(err_hs.detach().cpu().numpy())

        # unnormalized teh tensors
        hs_pred = unnormalize_hs(
            hs_pred,
            cfg.DATASET.TRANSFORMS.NORMAL_HS_MEAN,
            cfg.DATASET.TRANSFORMS.NORMAL_HS_STD,
        )
        hs_tensor = unnormalize_hs(
            hs_tensor,
            cfg.DATASET.TRANSFORMS.NORMAL_HS_MEAN,
            cfg.DATASET.TRANSFORMS.NORMAL_HS_STD,
        )
        rgb_tensor = unnormalize_hs(
            rgb_tensor,
            cfg.DATASET.TRANSFORMS.NORMAL_RGB_MEAN,
            cfg.DATASET.TRANSFORMS.NORMAL_RGB_STD,
        )

        # if vad_count in record_idx and writer is not None:
        #     valid_record = add_one_sample_val(
        #         valid_record, rgb_tensor, hs_tensor, hs_pred, err_feat
        #     )

        if save_dir is not None and isinstance(hs_pred, torch.Tensor):
            hs_pred_save = hs_pred[0].detach().cpu().clamp(0, 1).numpy()
            hs_pred_save = np.transpose(hs_pred_save, (0, 2, 1))  # 31, 512, 482
            hs_pred_all_valid = np.all(np.linalg.norm(hs_pred_save, axis=0) > 0)
            # print(f'output: {hs_pred_all_valid}')
            np.save(os.path.join(save_dir, "%05d.npy" % save_count), hs_pred_save)

            hsierr_norm_2 = torch.linalg.norm(
                hs_pred - hs_tensor, ord=2, dim=1, keepdim=False
            )
            hsierr_norm_2 = hsierr_norm_2[0].detach().cpu().numpy()
            
            err_norm_2 = [hsierr_norm_2]

            if err_feat is not None:
                err_feat_n2 = torch.linalg.norm(err_feat, ord=2, dim=1, keepdim=False)
                err_feat_n2 = err_feat_n2[0].detach().cpu().numpy()
                err_norm_2.append(err_feat_n2)

                # mean norm 2
                result_dict['mean_us'].append(np.mean(err_feat_n2))
                result_dict['area_us'].append(np.mean((err_feat_n2 > 0.1).astype(np.float32)))

            rgb_np = rgb_tensor[0].detach().cpu().numpy()
            rgb_np = np.transpose(rgb_np, (1, 2, 0)).astype(np.float32)
            rgb_h = rgb_np * 0.5

            ## this part for binary visualization
            # abv_norm_2 = [n2 > 0.1 for n2 in err_norm_2]
            # err_vis = [
            #     (
            #         np.stack(
            #             [
            #                 abv.astype(np.float32),
            #                 np.zeros_like(abv),
            #                 np.zeros_like(abv),
            #             ],
            #             axis=-1,
            #         )
            #         * 0.5
            #         + rgb_h
            #     )
            #     for abv in abv_norm_2
            # ]
            err_vis = [
                _visualize_efrehr(tt, 0.2) for tt in err_norm_2
            ]
            
            
            err_vis.append(rgb_np)
            err_vis_uint8 = [
                np.round(vis * 255).clip(0, 255).astype(np.uint8) for vis in err_vis
            ]
            cv2.imwrite(
                os.path.join(save_dir, "%04d_rgb.png" % vad_count),
                cv2.cvtColor(err_vis_uint8[-1], cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                os.path.join(save_dir, "%04d_ehr.png" % vad_count),
                cv2.cvtColor(err_vis_uint8[0], cv2.COLOR_RGB2BGR),
            )
            if len(err_vis_uint8) > 2:
                cv2.imwrite(
                    os.path.join(save_dir, "%04d_efr.png" % vad_count),
                    cv2.cvtColor(err_vis_uint8[1], cv2.COLOR_RGB2BGR),
                )

            save_count += 1

        for name, func in function_dict.items():
            # if name == "mean_nonzero":
            #     # if attn is not None:
            #     #     metric = func(attn, 0.05)
            #     else:
            #         continue
            # else:
            hs_pred = hs_pred.detach().clone()
            hs_tensor = hs_tensor.detach().clone()
            metric = func(hs_pred, hs_tensor)
            metric = metric.detach().cpu().item()
            if not np.isnan(metric):
                result_dict[name].append(metric)
            else:
                print(f'Idx: {vad_count}, metric: {name} is NAN')

        vad_count += 1

    if valid_record is not None and writer is not None:
        writer.add_image("VAL_ERR", valid_record, global_step, dataformats="HWC")

    # valid_record = np.round(valid_record * 255).astype(np.uint8)
    # valid_record = cv2.cvtColor(valid_record, cv2.COLOR_RGB2BGR)
    # cv2.imwrite("Errors.png", valid_record)

    logging_info = "Metrics at global step %d:" % global_step
    for name, v_list in result_dict.items():
        assert isinstance(name, str)
        if len(v_list) == 0:
            continue
        value = np.mean(v_list)
        logging_info += "\t%s: %.4f" % (name.upper(), value)
        if writer is not None:
            writer.add_scalar("VAL_" + name.upper(), value, global_step=global_step)

    sorted_psnr = np.sort(result_dict["psnr"])
    top30_psnr = np.mean(sorted_psnr[25:])
    last20_psnr = np.mean(sorted_psnr[:25])
    logging_info += "  TOP25PSNR: %.4f, LAST25: %.4f" % (top30_psnr, last20_psnr)
    print(logging_info)

    if save_dir is not None:
        np.save(os.path.join(save_dir, "metrics.npy"), result_dict)

    if save_err_img is not None:
        if len(error_feat_list) > 0:
            img_err_feat = draw_histogram_err(
                error_feat_list, os.path.join(save_err_img, "Feat_Error_Hist.png")
            )
        if len(error_hsi_list) > 0:
            img_err_hsi = draw_histogram_err(
                error_hsi_list, os.path.join(save_err_img, "HSI_Error_Hist.png")
            )
        if len(error_feat_list) > 0 and len(error_hsi_list) > 0:
            img_cor = draw_scatter_point(
                error_hsi_list,
                error_feat_list,
                os.path.join(save_err_img, "FEAT_HIS_COOR.png"),
            )
    
    # return the PSNR as validation
    return np.mean(result_dict["psnr"])


def main():
    cfg = get_default_config()
    args = parse_args()
    if args.cfg is not None:
        cfg.merge_from_file(args.cfg)
    if args.dataset_root is not None:
        cfg.DATASET.ROOT = args.dataset_root

    cfg = reset_some_value(cfg)
    if args.dataset is None:
        dataloader = get_valid_load(cfg)
    else:
        dataloader = get_valid_load(cfg, args.dataset)
    model = build_model(cfg)
    # model.cuda()

    # load the parameters
    if args.load is not None:
        ckpt = torch.load(args.load, map_location="cpu")["model_state"]
        try:
            model.load_state_dict(ckpt)
        except:
            model.load_state_dict(
                {k.replace("_orig_mod.", ""): v for k, v in ckpt.items()}, strict=True
            )
    model.cuda()

    # writer = SummaryWriter('log/temp')
    validate_model(
        cfg,
        model,
        dataloader,
        pad=cfg.VALIDATE_PAD,
        save_dir=args.save,
        save_err_img=args.saveerr,
    )


if __name__ == "__main__":
    main()
