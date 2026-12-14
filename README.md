# Uncertainty-Aware Hyperspectral Image Reconstruction from RGB Measurements Using Unrolled Sparse Coding

## Introduction

This repository contains the official implementation of **HSISCN (Hyperspectral Image Sparse Coding Network)**, a deep learning framework designed for hyperspectral image reconstruction from RGB. HSISCN leverages the sparse prior of the spectrums and model the HSI and RGB with coupled dicionaries, which enables the uncertainty prediction of the HSI output.

### Architecture

![HSISCN Architecture](./figures/archi_jstsp.png)
*Figure 1: Overview of the HSISCN architecture.*

The proposed network consists of feature extraction, sparse coding and reconstruction. The uncertainty is predicted by the reconstruction error of the RGB features, which measures how far is the prediction from the trained sparse model. 
The predicted uncertainty scores and HSI errors are like this:

![Example Output](./figures/example.png)

## Requirements

- Python >= 3.8
- PyTorch >= 1.13 (tested with PyTorch 2.0.1 + CUDA 11.7)
- CUDA (for GPU acceleration)
- Additional dependencies listed in `requirements.txt`

## Installation

1. Clone the repository:
```bash
git clone https://github.com/OliveMY/hsi-scn
cd hsi-scn
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Dataset Preparation

### Data Preprocessing

Since our model assumes the linear degradation model from HSI to RGB, to use our model, you need to first synthesize the degraded RGB images from the hyperspectral ones.
The RGB images are rendered with the camera spectral response in `data/cie_files/a.pkl`, standardized with the statistics of the rendered ARAD training set, and saved as 8-bit PNG files.
To preprocess the hyperspectral datasets, run:

```bash
# ARAD-1K (NTIRE 2022): expects <input_dir>/Train_spectral/*.mat and <input_dir>/Valid_spectral/*.mat
python preprocess.py --dataset ARAD --input_dir /path/to/raw/ARAD --output_dir ./preprocessed_data/ARAD

# ICVL: expects <input_dir>/original/*.mat
python preprocess.py --dataset ICVL --input_dir /path/to/raw/ICVL --output_dir ./preprocessed_data/ICVL
```

**Arguments:**
- `--dataset`: `ARAD` or `ICVL`
- `--input_dir`: Path to the raw hyperspectral dataset
- `--output_dir`: Path to save the preprocessed data (default: same as `--input_dir`). The spectral folders are symlinked into it, so it can be used directly as the dataset root.

The data loaders expect the following layout:

```
preprocessed_data
├── ARAD
│   ├── Train_spectral/ARAD_1K_0001.mat ...   (899 training cubes)
│   ├── Train_RGB_re/ARAD_1K_0001.png ...
│   ├── Valid_spectral/ARAD_1K_0901.mat ...   (50 validation cubes)
│   └── Valid_RGB_re/ARAD_1K_0901.png ...
└── ICVL
    ├── original/<scene>.mat                  (hyperspectral cubes)
    └── rendered_dso2/<scene>.png             (rendered RGB images)
```

For ICVL, we use 35 scenes for training and 35 scenes for testing (the split is defined in `data/icvl_list.py`), and both the cubes and the RGB images are downsampled by a factor of 0.3 when loaded.

### Pre-processed Datasets

We provide the pre-processed datasets used in our experiments (hyperspectral cubes + rendered RGB images):

| Dataset | File | Size | Download |
|---------|------|------|----------|
| ARAD-1K | `ARAD.zip` | ~22 GB | [Google Drive](https://drive.google.com/file/d/1wb26w4CH4iDRT5XsORRh6l-EF24OSg1K/view?usp=drive_link) |
| ICVL | `ICVL.zip` | ~12 GB | [Google Drive](https://drive.google.com/file/d/1PcAr_dQZ8nG7qCtH4kOopnHEvBnHfkrS/view?usp=drive_link) |

The SHA-256 checksums of all the released files (datasets and checkpoints) are in [`SHA256SUMS`](https://drive.google.com/file/d/1QWYccw1u70JkRVU47rwuyAT8qiBfe88T/view?usp=drive_link).

Extract them into the `./preprocessed_data` directory, which gives the layout above:

```bash
mkdir -p preprocessed_data
unzip ARAD.zip -d preprocessed_data
unzip ICVL.zip -d preprocessed_data
```

If your data is stored elsewhere, either change `DATASET.ROOT` in the config file or pass `-d /path/to/dataset_root` to `train.py` / `validate.py`.

## Usage

### Training

The configs used in the paper are in the `./configs` folder:

| Config | Description |
|--------|-------------|
| `configs/hsiscn_arad.yaml` | ARAD, stage 1: train the whole network from scratch (300k iterations) |
| `configs/hsiscn_arad_ft.yaml` | ARAD, stage 2: freeze the backbone of the stage-1 model and re-train the coupled sparse coding layer (100k iterations) |
| `configs/hsiscn_icvl.yaml` | ICVL: fine-tune the ARAD stage-1 model on the ICVL training scenes (60k iterations) |

```bash
# ARAD, stage 1
python train.py --cfg ./configs/hsiscn_arad.yaml
# ARAD, stage 2 (loads log/hsiscn_arad/BestPSNR.pth through MODEL.LOAD_BB)
python train.py --cfg ./configs/hsiscn_arad_ft.yaml
# ICVL (loads log/hsiscn_arad/BestPSNR.pth through MODEL.LOAD)
python train.py --cfg ./configs/hsiscn_icvl.yaml
```

Notes:
- The model is validated every 1k iterations; the latest validated model is saved as `BestPSNR.pth` in `TRAIN.LOG`, together with the tensorboard logs. A snapshot `IterXXXXX.pth` (about 400 MB) is also saved every 3k iterations, i.e. about 40 GB for the 300k iterations of stage 1.
- The paper models were trained on a single GPU (`CUDA_VISIBLE_DEVICES=0 python train.py ...`, about 16 GB of GPU memory). If more than one GPU is visible, the script switches to `DistributedDataParallel` on all of them with `DATASET.BATCH_SIZE` samples per GPU; this path was not used for the paper.
- With `DATASET.PRELOAD: True`, the decoded training set is cached in memory (about 30 GB for ARAD).

### Validation/Testing

To evaluate the trained model on test data, you need the same config file to define the model:

```bash
python validate.py --cfg ./configs/your_config_file --load your_ckpt_path --save ./tmp_output --saveerr hsi_err_path
```

**Key Arguments:**
- `--load`: Path to checkpoint to load
- `--save`: Directory to save the predicted HSI (`.npy`), the visualized uncertainty score (`*_efr.png`) and the visualized hyperspectral reconstruction error (`*_ehr.png`), default is "None" (Not saving).
- `--saveerr`: Directory to save the histograms / correlation plot of the uncertainty score and the reconstruction error, default is "None" (Not saving)
- `-d`: Dataset root, overrides `DATASET.ROOT` of the config file

We provide pre-trained models for the following configurations:

| Model  | Dataset | PSNR | SSIM | Download |
|-------|---------|------|------|----------|
| HSISCN-ARAD | ARAD | 39.24 dB | 0.9874 | [`ARAD.pth` - Google Drive](https://drive.google.com/file/d/1IR2IDAmUzakjDTZ5CPSyoNonlJ4d__Ko/view?usp=drive_link) |
| HSISCN-ICVL | ICVL | 44.88 dB | 0.9960 | [`ICVL.pth` - Google Drive](https://drive.google.com/file/d/1CirG0kwlMn4GzxljrIHbJR5YaJmccD69/view?usp=drive_link) |

> **Note:** the table lists the numbers reported in the paper. The original ARAD checkpoint used for the paper could not be recovered, so the released `ARAD.pth` is a re-trained model. It reaches 39.25 dB PSNR / 0.9867 SSIM (paper: 39.24 dB / 0.9874); this small SSIM difference does not affect the claims of the paper. The released `ICVL.pth` reproduces the paper numbers.

Download the pre-trained models and place them in the `./checkpoints` directory, then run:

```bash
python validate.py --cfg ./configs/hsiscn_arad_ft.yaml --load ./checkpoints/ARAD.pth
# MRAE: 0.0881  SAM: 0.0688  PSNR: 39.2496  SSIM: 0.9867  UIQI: 0.5987  ERGAS: 5.5641

python validate.py --cfg ./configs/hsiscn_icvl.yaml --load ./checkpoints/ICVL.pth
# MRAE: 0.0150  SAM: 0.0179  PSNR: 44.8780  SSIM: 0.9960  UIQI: 0.7222  ERGAS: 0.7560
```

<!-- ### Visual Comparisons

![Qualitative Results](./figures/results.png)
*Figure 2: Visual comparison of super-resolution results.* -->

## Citation

If you find this work useful for your research, please cite our paper:

```bibtex
@inproceedings{ma2025hyperspectral,
  title={Hyperspectral Image Reconstruction with Unseen Material Detection},
  author={Ma, Ye and Lin, Songnan and Wen, Bihan},
  booktitle={ICASSP 2025-2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={1--5},
  year={2025},
  organization={IEEE}
}
```

## License

This project, including the code, the pre-trained models and the pre-processed data we release, is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/) - see the [LICENSE](LICENSE) file for details. It may be used, shared and adapted for **non-commercial purposes only**, with appropriate credit. For commercial use, please contact the authors.

The pre-processed datasets are derived from [ARAD-1K](https://github.com/boazarad/NTIRE2022_spectral) and [ICVL](https://icvl.cs.bgu.ac.il/hyperspectral/); their use is also subject to the terms of the original datasets.

<!-- ## Acknowledgments

We thank [acknowledgments, funding sources, etc.]. -->

## TODO

- [x] Upload the preprocessed data
- [x] Upload the pre-trained model

## Contact

For questions or issues, please contact:
- **Name**: Ma Ye
- **Email**: ye.ma@ntu.edu.sg
- **GitHub Issues**: [https://github.com/OliveMY/hsi-scn/issues](https://github.com/OliveMY/hsi-scn/issues)
