"""uint16 token dosyasından (memmap) sabit pencereli (x, y) örnekleri veren veri kümesi."""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenDataset(Dataset):
    """y, x'in bir token kaydırılmışıdır; pencere adımı varsayılan olarak pencere boyu."""

    def __init__(
        self,
        bin_path: Union[str, Path],
        block_size: int = 32,
        stride: Optional[int] = None,
        use_streaming: bool = True,
    ):
        self.block_size = block_size
        self.stride = stride if stride is not None else block_size
        self.use_streaming = use_streaming
        bin_path = Path(bin_path)
        self._bin_path = bin_path

        # Dosyanın npy formatında mı yoksa ham uint16 binary (memmap) formatında mı olduğunu tespit et
        is_npy = False
        with open(bin_path, "rb") as f:
            header = f.read(6)
            if header == b"\x93NUMPY":
                is_npy = True
        self._is_npy = is_npy

        if is_npy and not use_streaming:
            self.data = np.load(bin_path).astype(np.int64)
            self._is_memmap = False
        elif is_npy and use_streaming:
            self.data = np.load(bin_path, mmap_mode="r")
            self._is_memmap = True
        else:
            self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
            self._is_memmap = True

        self._length = len(self.data)

    def __getstate__(self):
        state = self.__dict__.copy()
        if self._is_memmap:
            state.pop("data", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._is_memmap:
            if self._is_npy:
                self.data = np.load(self._bin_path, mmap_mode="r")
            else:
                self.data = np.memmap(self._bin_path, dtype=np.uint16, mode="r")

    def __len__(self) -> int:
        if self._length < self.block_size + 1:
            return 0
        return (self._length - 1) // self.stride

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        x = np.array(self.data[start : start + self.block_size], dtype=np.int64)
        y = np.array(self.data[start + 1 : start + self.block_size + 1], dtype=np.int64)
        return torch.from_numpy(x).long(), torch.from_numpy(y).long()
