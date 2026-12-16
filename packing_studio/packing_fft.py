from collections import OrderedDict
from copy import copy
from math import prod
from threading import Lock

import numpy as np
from scipy import fft

from .compute_device import torch_accelerator


FFT_AXES = (-3, -2, -1)
BATCH_SIZE = 24
CACHE_BYTES = 96 * 1024**2
AUTO_GPU_CELLS = 80_000
AUTO_GPU_BATCH = 16


class SpectrumCache:
    def __init__(self):
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = Lock()

    def get(self, key):
        with self.lock:
            if key in self.entries:
                _, spectrum = self.entries[key]
                self.entries.move_to_end(key)
                return spectrum

    def put(self, key, solids, spectrum):
        size = spectrum.nbytes
        if size > CACHE_BYTES:
            return
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return
            while self.bytes + size > CACHE_BYTES:
                _, (_, oldest) = self.entries.popitem(last=False)
                self.bytes -= oldest.nbytes
            self.entries[key] = (solids, spectrum)
            self.bytes += size


class PackingFFT:
    def __init__(self, shape, *, use_gpu=None):
        """Evaluate valid translations on a grid padded to at least the box size."""
        self.shape = tuple(fft.next_fast_len(int(size), real=True) for size in shape)
        cells = prod(self.shape)
        self.use_gpu = use_gpu is not False and cells >= (24_000 if use_gpu else AUTO_GPU_CELLS)
        self.min_gpu_batch = 8 if use_gpu else AUTO_GPU_BATCH
        self.batch_size = min(BATCH_SIZE, max(1, CACHE_BYTES // (16 * cells)))
        self.cache = SpectrumCache()
        self.gpu_lock = Lock()
        self.occupied = None
        self.cpu_spectrum = None
        self.gpu_spectrum = None

    def fork(self):
        branch = copy(self)
        branch.occupied = branch.cpu_spectrum = branch.gpu_spectrum = None
        return branch

    def free(self, occupied, solids, limits, overlap_limits=None):
        if occupied is not self.occupied:
            self.occupied = occupied
            self.cpu_spectrum = self.gpu_spectrum = None
        for start in range(0, len(solids), self.batch_size):
            batch = solids[start:start + self.batch_size]
            windows = limits[start:start + self.batch_size]
            thresholds = None if overlap_limits is None else overlap_limits[start:start + self.batch_size]
            if self.use_gpu and len(batch) >= self.min_gpu_batch:
                torch, device = torch_accelerator()
                if device is not None:
                    try:
                        with self.gpu_lock:
                            result = self.gpu_free(torch, device, batch, windows, thresholds)
                    except RuntimeError:
                        self.use_gpu = False
                        self.gpu_spectrum = None
                    else:
                        for mask, window in zip(result, windows):
                            yield mask[window]
                        continue
            yield from self.cpu_free(batch, windows, thresholds)

    def cpu_free(self, batch, windows, thresholds):
        if self.cpu_spectrum is None:
            self.cpu_spectrum = fft.rfftn(self.occupied.astype(np.float32), s=self.shape)
        if thresholds is None:
            thresholds = (0,) * len(batch)
        for solid, window, threshold in zip(batch, windows, thresholds):
            key = ('cpu', id(solid))
            spectrum = self.cache.get(key)
            if spectrum is None:
                spectrum = fft.rfftn(solid.astype(np.float32), s=self.shape).conj()
                self.cache.put(key, (solid,), spectrum)
            count = fft.irfftn(self.cpu_spectrum * spectrum, s=self.shape)
            yield count[window] < threshold + .5

    def gpu_free(self, torch, device, batch, windows, thresholds):
        if self.gpu_spectrum is None:
            occupied = torch.from_numpy(self.occupied).to(device=device, dtype=torch.float32)
            self.gpu_spectrum = torch.fft.rfftn(occupied, s=self.shape)
        key = ('gpu', *(id(solid) for solid in batch))
        spectra = self.cache.get(key)
        if spectra is None:
            size = tuple(map(max, zip(*(solid.shape for solid in batch))))
            packed = np.zeros((len(batch), *size), dtype=bool)
            for row, solid in zip(packed, batch):
                row[tuple(slice(size) for size in solid.shape)] = solid
            packed = torch.from_numpy(packed).to(device).float()
            spectra = torch.fft.rfftn(packed, s=self.shape, dim=FFT_AXES).conj()
            self.cache.put(key, batch, spectra)
        count = torch.fft.irfftn(self.gpu_spectrum * spectra, s=self.shape, dim=FFT_AXES)
        needed = tuple(
            slice(max(axis.stop for axis in spans))
            if all(axis.stop is not None and axis.stop >= 0 and (axis.start is None or axis.start >= 0)
                   and axis.step in (None, 1) for axis in spans)
            else slice(None)
            for spans in zip(*windows)
        )
        cutoff = .5 if thresholds is None else torch.tensor(
            thresholds, device=device, dtype=torch.float32,
        ).reshape(-1, 1, 1, 1) + .5
        return (count[(slice(None), *needed)] < cutoff).cpu().numpy()

