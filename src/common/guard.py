"""Keep a run inside the machine's limits: a slow or failed run is fine, a frozen computer is not.

- hard cap on PyTorch's GPU memory: going over raises OOM instead of spilling into system RAM
- waits for enough free RAM before starting; a watchdog kills this process (only this one) if RAM runs low
- below-normal CPU priority, so the desktop stays responsive
"""
import os
import threading
import time

import psutil
import pynvml
import torch

KILLED_RAM = 3   # exit code used by the watchdog


def peak_ram():
    """Peak RAM of this process since it started (current RAM where the OS has no peak counter)."""
    mem = psutil.Process().memory_info()
    return getattr(mem, "peak_wset", mem.rss)


def apply(gpu_cap_gb=13.0, start_free_ram_gb=5.0, min_free_ram_gb=1.5):
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    torch.set_num_threads(6)
    while psutil.virtual_memory().available < start_free_ram_gb * 2**30:
        print(f"waiting for {start_free_ram_gb} GB of free RAM", flush=True)
        time.sleep(30)
    pynvml.nvmlInit()
    mem = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
    cap = min(gpu_cap_gb * 2**30, mem.free - 0.7 * 2**30)    # leave room for whatever else uses the GPU
    torch.cuda.set_per_process_memory_fraction(max(cap, 0) / torch.cuda.get_device_properties(0).total_memory)

    def watchdog():
        while True:
            if psutil.virtual_memory().available < min_free_ram_gb * 2**30:
                print("KILLED: free RAM below limit", flush=True)
                os._exit(KILLED_RAM)
            time.sleep(0.5)

    threading.Thread(target=watchdog, daemon=True).start()
    return cap / 2**30
