"""Synthesize the RGB measurements used by HSISCN from hyperspectral cubes.

The RGB images are rendered with the camera spectral response stored in
``data/cie_files/a.pkl``. The rendered images are then standardized channel-wise
with the statistics of the rendered ARAD training set and mapped to the ImageNet
mean / std before being saved as 8-bit PNG files:

    rgb = clip((rendered - ARAD_mean) / ARAD_std * imagenet_std + imagenet_mean, 0, 1)

Expected layout of ``--input_dir``:

    ARAD:  <input_dir>/Train_spectral/*.mat, <input_dir>/Valid_spectral/*.mat
    ICVL:  <input_dir>/original/*.mat

Outputs (the layout read by the data loaders):

    ARAD:  <output_dir>/Train_RGB_re/*.png, <output_dir>/Valid_RGB_re/*.png
    ICVL:  <output_dir>/rendered_dso2/*.png

If ``--output_dir`` differs from ``--input_dir``, the spectral folders are
symlinked into ``--output_dir`` so that it can be used directly as DATASET.ROOT.
"""

import argparse
import glob
import os

import cv2
import numpy as np
import tqdm

from data.icvl_list import ICVL_FT_DATA
from data.utils import RenderMS, read_mat

RESPONSE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "cie_files", "a.pkl"
)
SPECS = np.linspace(400, 700, 31)

# Channel-wise statistics of the rendered ARAD training set (before standardization).
# These are the exact values used to generate the data of the paper.
ARAD_RENDERED_MEAN = [1498779.53307443, 1098586.1716434, 697159.18264247]
ARAD_RENDERED_STD = [1538770.0081978, 1156400.15753674, 816631.25401952]
TARGET_MEAN = [0.485, 0.456, 0.406]
TARGET_STD = [0.229, 0.224, 0.225]


def parse_args():
    parser = argparse.ArgumentParser("Render RGB images from hyperspectral cubes")
    parser.add_argument("--dataset", type=str, required=True, choices=["ARAD", "ICVL"])
    parser.add_argument("--input_dir", type=str, required=True, help="Root of the raw dataset")
    parser.add_argument(
        "--output_dir", type=str, default=None, help="Root of the processed dataset (default: input_dir)"
    )
    parser.add_argument(
        "--recompute_stats",
        action="store_true",
        help="(ARAD only) recompute the mean/std from the rendered training set "
        "instead of using the values used in the paper",
    )
    parser.add_argument(
        "--all", action="store_true", help="(ICVL only) render every .mat file, not only the 70 used scenes"
    )
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.input_dir
    return args


def load_arad_cube(mat_path: str) -> np.ndarray:
    """Returns the cube as H x W x 31, float32 in [0, 1]"""
    mat = read_mat(mat_path, "cube")
    return np.transpose(mat, (2, 1, 0))


def load_icvl_cube(mat_path: str) -> np.ndarray:
    """Returns the cube as H x W x 31, float32 in [0, 1]"""
    mat = read_mat(mat_path)
    if "__header__" in mat.keys():
        mat = mat["ref"].astype(np.float32) / 4095.0
    else:
        mat = np.transpose(mat["rad"], (1, 2, 0))[::-1, :, :]
        mat = mat.astype(np.float32) / 4095.0
    return mat


def to_uint8_bgr(rendered: np.ndarray, mean, std) -> np.ndarray:
    mean = np.asarray(mean, dtype=np.float64).reshape(1, 1, 3)
    std = np.asarray(std, dtype=np.float64).reshape(1, 1, 3)
    img = (rendered - mean) / std
    img = img * TARGET_STD + TARGET_MEAN
    img = np.clip(img, 0, 1.0)
    img = np.round(img * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def link_spectral_dir(input_dir: str, output_dir: str, name: str):
    src = os.path.abspath(os.path.join(input_dir, name))
    dst = os.path.join(output_dir, name)
    if os.path.abspath(dst) != src and not os.path.exists(dst):
        os.symlink(src, dst)


def render_arad(args, renderer: RenderMS):
    mean, std = ARAD_RENDERED_MEAN, ARAD_RENDERED_STD
    for set_name in ("Train", "Valid"):
        mat_files = sorted(glob.glob(os.path.join(args.input_dir, set_name + "_spectral", "*.mat")))
        assert len(mat_files) > 0, "No .mat file found in %s_spectral" % set_name
        out_dir = os.path.join(args.output_dir, set_name + "_RGB_re")
        os.makedirs(out_dir, exist_ok=True)
        link_spectral_dir(args.input_dir, args.output_dir, set_name + "_spectral")

        if set_name == "Train" and args.recompute_stats:
            s, s_sq, count = np.zeros(3), np.zeros(3), 0
            for mat_file in tqdm.tqdm(mat_files, desc="ARAD train statistics"):
                rendered = renderer.render_ms(load_arad_cube(mat_file), SPECS).astype(np.float64)
                s += rendered.sum(axis=(0, 1))
                s_sq += (rendered**2).sum(axis=(0, 1))
                count += rendered.shape[0] * rendered.shape[1]
            mean = s / count
            std = np.sqrt(s_sq / count - mean**2)
            print("Rendered mean:", mean, "std:", std)
            np.save(os.path.join(args.output_dir, "rgb_mean.npy"), mean)
            np.save(os.path.join(args.output_dir, "rgb_std.npy"), std)

        for mat_file in tqdm.tqdm(mat_files, desc="ARAD %s" % set_name):
            rendered = renderer.render_ms(load_arad_cube(mat_file), SPECS)
            save_name = os.path.basename(mat_file).replace(".mat", ".png")
            cv2.imwrite(os.path.join(out_dir, save_name), to_uint8_bgr(rendered, mean, std))


def render_icvl(args, renderer: RenderMS):
    mat_dir = os.path.join(args.input_dir, "original")
    if args.all:
        mat_files = sorted(
            f for f in glob.glob(os.path.join(mat_dir, "*.mat")) if not f.endswith("_31c.mat")
        )
    else:
        names = sorted(set(ICVL_FT_DATA.keys()) | set(ICVL_FT_DATA.values()))
        mat_files = [os.path.join(mat_dir, name + ".mat") for name in names]
        missing = [f for f in mat_files if not os.path.exists(f)]
        assert len(missing) == 0, "Missing ICVL files: %s" % missing
    out_dir = os.path.join(args.output_dir, "rendered_dso2")
    os.makedirs(out_dir, exist_ok=True)
    link_spectral_dir(args.input_dir, args.output_dir, "original")

    for mat_file in tqdm.tqdm(mat_files, desc="ICVL"):
        rendered = renderer.render_ms(load_icvl_cube(mat_file), SPECS)
        save_name = os.path.basename(mat_file).replace(".mat", ".png")
        cv2.imwrite(
            os.path.join(out_dir, save_name),
            to_uint8_bgr(rendered, ARAD_RENDERED_MEAN, ARAD_RENDERED_STD),
        )


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    renderer = RenderMS(RESPONSE_FILE)
    if args.dataset == "ARAD":
        render_arad(args, renderer)
    else:
        render_icvl(args, renderer)


if __name__ == "__main__":
    main()
