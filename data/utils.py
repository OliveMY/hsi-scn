import glob
import math
import h5py
import scipy.io as sio
import numpy as np
from scipy import integrate
import scipy.interpolate as si
import pickle

import tqdm
import os
import cv2

import torch
from torch.utils.data import Sampler
import torch.distributed as dist
from typing import Iterator, Optional, List
import pandas as pd

from multiprocessing import Process, resource_tracker
from multiprocessing.shared_memory import SharedMemory


class DSBalanceSampler(Sampler):
    def __init__(self, datasets) -> None:
        weights = []
        len_cum = 0
        for ds in datasets:
            weights.extend([len(ds)] * len(ds))
            len_cum += len(ds)
        self.weights = len_cum - torch.as_tensor(weights, dtype=torch.double)
        # self.num_samples = len_cum
        self.replacement = True
        self.num_samples = len_cum
    
    def __iter__(self) -> Iterator:
        rand_tensor = torch.multinomial(
            self.weights, self.num_samples, self.replacement, generator=None
        )
        indices = rand_tensor.tolist()
        return iter(indices)
    
    def __len__(self):
        return self.num_samples


class DistDSBalanceSampler(Sampler):
    def __init__(
        self,
        datasets,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        weights = []
        len_cum = 0
        for ds in datasets:
            weights.extend([len(ds)] * len(ds))
            len_cum += len(ds)
        self.weights = len_cum - torch.as_tensor(weights, dtype=torch.double)
        self.replacement = True

        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]"
            )

        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.drop_last = drop_last
        # If the dataset length is evenly divisible by # of replicas, then there
        # is no need to drop any data, since the dataset will be split equally.
        if self.drop_last and len_cum % self.num_replicas != 0:  # type: ignore[arg-type]
            # Split to nearest available length that is evenly divisible.
            # This is to ensure each rank receives the same amount of data when
            # using this Sampler.
            self.num_samples = math.ceil(
                (len_cum - self.num_replicas) / self.num_replicas  # type: ignore[arg-type]
            )
        else:
            self.num_samples = math.ceil(len_cum / self.num_replicas)  # type: ignore[arg-type]
        self.total_size = self.num_samples * self.num_replicas
        self.seed = seed

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        rand_tensor = torch.multinomial(
            self.weights, self.total_size, self.replacement, generator=g
        )
        indices = rand_tensor.tolist()
        indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        r"""
        Set the epoch for this sampler.

        When :attr:`shuffle=True`, this ensures all replicas
        use a different random ordering for each epoch. Otherwise, the next iteration of this
        sampler will yield the same ordering.

        Args:
            epoch (int): Epoch number.
        """
        self.epoch = epoch

def remove_shm_from_resource_tracker():
    """Monkey-patch multiprocessing.resource_tracker so SharedMemory won't be tracked

    More details at: https://bugs.python.org/issue38119
    """

    def fix_register(name, rtype):
        if rtype == "shared_memory":
            return
        return resource_tracker._resource_tracker.register(name, rtype)
    resource_tracker.register = fix_register

    def fix_unregister(name, rtype):
        if rtype == "shared_memory":
            return
        return resource_tracker._resource_tracker.unregister(name, rtype)
    resource_tracker.unregister = fix_unregister

    if "shared_memory" in resource_tracker._CLEANUP_FUNCS:
        del resource_tracker._CLEANUP_FUNCS["shared_memory"]

def read_mat(mat_file_path: str, name: str = None):
    """_summary_

    Args:
        mat_file_path (_type_): _description_
    """

    def _read_mat_sio():
        mat = sio.loadmat(mat_file_path)
        return mat

    def _read_mat_h5():
        f = h5py.File(mat_file_path, "r")
        if name is not None:
            data = f.get(name=name)
            mat = np.array(data)
        else:
            mat = dict(f.items())
            for key, value in mat.items():
                mat[key] = np.array(value)

        return mat

    try:
        mat = _read_mat_sio()
    except:
        mat = _read_mat_h5()
    return mat


def read_response_dso(file_path: str):
    with open(file_path, "rb") as f:
        loaded = pickle.load(f)
    srfs = np.array(loaded["SRF"])
    specs = np.array(loaded["dispwl"])
    b, g, r = srfs
    return b, g, r, specs


class RenderMS(object):
    def __init__(self, cie_file_path: str, analog_gain:List[float]=[2.01122684, 1.0, 1.697217033]) -> None:
        self.cie_file_path = cie_file_path
        self.spec = []
        self.x = []
        self.y = []
        self.z = []
        if cie_file_path.endswith("csv"):
            self._read_cie_file_csv()
        elif cie_file_path.endswith("pkl"):
            self._read_cie_file_pkl()
        else:
            raise NotImplementedError
        # self.analog_gain = np.array([2.2933984, 1, 1.62308182]).reshape(1,1,3)
        self.analog_gain = np.array(analog_gain).reshape(1, 1, 3)

    def _read_cie_file_csv(self):
        with open(self.cie_file_path, "r") as f:
            lines = f.readlines()
        for line in lines:
            spec, x, y, z = line.split(",")
            self.spec.append(float(spec.strip("\r").strip("\n")))
            self.x.append(float(x.strip("\r").strip("\n")))
            self.y.append(float(y.strip("\r").strip("\n")))
            self.z.append(float(z.strip("\r").strip("\n")))
        self.x = np.array(self.x)
        self.y = np.array(self.y)
        self.z = np.array(self.z)
        self.spec = np.array(self.spec)
        # df = pd.read_csv(self.cie_file_path)
        # self.x = df['R'].to_numpy()
        # self.y = (df['G1'].to_numpy()+df['G2'].to_numpy()) / 2.0
        # self.z = df['B'].to_numpy()
        # self.spec = df['Wavelength[nm]'].to_numpy()
        # print(self.spec, self.x, self.y, self.z)
        

    def _read_cie_file_pkl(self):
        b, g, r, specs = read_response_dso(self.cie_file_path)
        self.x = r
        self.y = g
        self.z = b
        self.spec = specs

    def render_ms(self, ms_response: np.ndarray, ms_spec: np.ndarray):
        ms_response = ms_response.astype(np.float32)
        rgb_result = np.zeros(
            (
                ms_response.shape[0],
                ms_response.shape[1],
                3,
            ),
            dtype=np.float32,
        )

        for i, color_response in enumerate([self.x, self.y, self.z]):
            inter_f = si.interp1d(self.spec, color_response, bounds_error=False, fill_value=0.0)
            response_index = inter_f(ms_spec)
            # rgb_result[..., i] = np.sum(ms_response * response_index[None, None, :], axis=2)#  / np.sum(response_index)
            # rgb_result[..., i] = integrate.trapezoid(
            #     ms_response * response_index[None, None, :], ms_spec, axis=2) / integrate.trapezoid(response_index, ms_spec)
            # print('%d: '%i, integrate.trapezoid(response_index, ms_spec))
            # if i == 0:
            #     # K = 1.0 / integrate.trapezoid(response_index, ms_spec)
            #     K = 1.0 / 5e6
            rgb_result[..., i] = integrate.trapezoid(
                ms_response * response_index[None, None, :], ms_spec, axis=2
            )
        rgb_result = rgb_result * self.analog_gain
        return rgb_result
    
    def interpolate_hsi(self, ms_response: np.ndarray, ms_spec: np.ndarray, target_spec: np.ndarray):
        inter_f = si.interp1d(ms_spec, ms_response, bounds_error=False, fill_value=0.0, axis=2)
        radiance_interpolated = inter_f(target_spec)
        return radiance_interpolated
