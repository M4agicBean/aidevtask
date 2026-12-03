import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

import psutil
import torch

from schema import ResourceUsage

GB = 1e9
CPU_THREADS = min(8, os.cpu_count() or 1)


@contextmanager
def timed(target: object, field: str) -> Iterator[None]:
    """ Mierzy czas bloku `with` i zapisuje go (w sekundach) w target.<field> """
    start = time.perf_counter()
    try:
        yield
    finally:
        setattr(target, field, round(time.perf_counter() - start, 2))


def peak_ram_bytes() -> int:
    """ Szczyt pamięci RAM procesu"""
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def gpu_used_bytes() -> int | None:
    """ Pamięć zajęta """
    try:
        import pynvml
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used
    except Exception:
        return None


def resource_usage(gpu_used_at_start: int | None) -> ResourceUsage:
    """
    Wywoływane raz, na końcu. `gpu_used_at_start` to gpu_used_bytes() sprzed załadowania modelu.
    """
    ram = peak_ram_bytes() / GB
    vram_torch = vram_gpu = gpu_name = None

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        vram_torch = torch.cuda.max_memory_reserved() / GB
        gpu_name = torch.cuda.get_device_name(0)
        used_now = gpu_used_bytes()

        if used_now is not None and gpu_used_at_start is not None:
            outside_torch = max(0, used_now - gpu_used_at_start - torch.cuda.memory_reserved())
            vram_gpu = vram_torch + outside_torch / GB

    return ResourceUsage(
        peak_ram_gb=round(ram, 2),
        peak_vram_torch_gb=None if vram_torch is None else round(vram_torch, 2),
        peak_vram_gpu_gb=None if vram_gpu is None else round(vram_gpu, 2),
        peak_ram_plus_vram_gb=round(ram + (vram_gpu or vram_torch or 0.0), 2),
        gpu_name=gpu_name,
    )
