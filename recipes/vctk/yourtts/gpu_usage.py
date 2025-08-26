import time
import psutil
import torch
from torch.utils.tensorboard import SummaryWriter

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:
    _NVML_OK = False
print(_NVML_OK)

def log_gpu_stats(writer: SummaryWriter, step: int):
    """Logs per-GPU utilization, memory, temp, power + CPU/RAM."""
    # CPU + system RAM (handy context)
    writer.add_scalar("sys/cpu_percent", psutil.cpu_percent(interval=None), step)
    ram = psutil.virtual_memory()
    writer.add_scalar("sys/ram_used_gb", ram.used / (1024**3), step)
    writer.add_scalar("sys/ram_percent", ram.percent, step)

    if not torch.cuda.is_available():
        writer.add_scalar("gpu/available", 0, step)
        return

    if _NVML_OK:
        device_count = pynvml.nvmlDeviceGetCount()
        for i in range(device_count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem  = pynvml.nvmlDeviceGetMemoryInfo(h)
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0  # W
            except pynvml.NVMLError:
                power = float("nan")

            ns = f"gpu{ i }"
            writer.add_scalar(f"{ns}/util_percent", util.gpu, step)
            writer.add_scalar(f"{ns}/mem_util_percent", util.memory, step)
            writer.add_scalar(f"{ns}/mem_used_gb", mem.used / (1024**3), step)
            writer.add_scalar(f"{ns}/mem_total_gb", mem.total / (1024**3), step)
            writer.add_scalar(f"{ns}/temp_c", temp, step)
            writer.add_scalar(f"{ns}/power_w", power, step)

    # Also log PyTorch’s view of allocator usage (per visible device)
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)
        ns = f"pytorch/gpu{i}"
        alloc = torch.cuda.memory_allocated(i) / (1024**2)
        reserved = torch.cuda.memory_reserved(i) / (1024**2)
        max_alloc = torch.cuda.max_memory_allocated(i) / (1024**2)
        max_reserved = torch.cuda.max_memory_reserved(i) / (1024**2)
        writer.add_scalar(f"{ns}/mem_allocated_mb", alloc, step)
        writer.add_scalar(f"{ns}/mem_reserved_mb", reserved, step)
        writer.add_scalar(f"{ns}/max_mem_allocated_mb", max_alloc, step)
        writer.add_scalar(f"{ns}/max_mem_reserved_mb", max_reserved, step)

def demo_loop():
    writer = SummaryWriter("runs/gpu_stats_demo")
    import time
import psutil
import torch
from torch.utils.tensorboard import SummaryWriter

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:
    _NVML_OK = False

def log_gpu_stats(writer: SummaryWriter, step: int):
    """Logs per-GPU utilization, memory, temp, power + CPU/RAM."""
    # CPU + system RAM (handy context)
    writer.add_scalar("sys/cpu_percent", psutil.cpu_percent(interval=None), step)
    ram = psutil.virtual_memory()
    writer.add_scalar("sys/ram_used_gb", ram.used / (1024**3), step)
    writer.add_scalar("sys/ram_percent", ram.percent, step)

    if not torch.cuda.is_available():
        writer.add_scalar("gpu/available", 0, step)
        return

    if _NVML_OK:
        device_count = pynvml.nvmlDeviceGetCount()
        for i in range(device_count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem  = pynvml.nvmlDeviceGetMemoryInfo(h)
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0  # W
            except pynvml.NVMLError:
                power = float("nan")

            ns = f"gpu{ i }"
            writer.add_scalar(f"{ns}/util_percent", util.gpu, step)
            writer.add_scalar(f"{ns}/mem_util_percent", util.memory, step)
            writer.add_scalar(f"{ns}/mem_used_gb", mem.used / (1024**3), step)
            writer.add_scalar(f"{ns}/mem_total_gb", mem.total / (1024**3), step)
            writer.add_scalar(f"{ns}/temp_c", temp, step)
            writer.add_scalar(f"{ns}/power_w", power, step)

    # Also log PyTorch’s view of allocator usage (per visible device)
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)
        ns = f"pytorch/gpu{i}"
        alloc = torch.cuda.memory_allocated(i) / (1024**2)
        reserved = torch.cuda.memory_reserved(i) / (1024**2)
        max_alloc = torch.cuda.max_memory_allocated(i) / (1024**2)
        max_reserved = torch.cuda.max_memory_reserved(i) / (1024**2)
        writer.add_scalar(f"{ns}/mem_allocated_mb", alloc, step)
        writer.add_scalar(f"{ns}/mem_reserved_mb", reserved, step)
        writer.add_scalar(f"{ns}/max_mem_allocated_mb", max_alloc, step)
        writer.add_scalar(f"{ns}/max_mem_reserved_mb", max_reserved, step)

def demo_loop():
    writer = SummaryWriter("runs/gpu_stats_demo")
    for step in range(100):
        # ... your training step here ...
        log_gpu_stats(writer, step)
        time.sleep(1)  # sample every second
    writer.close()

if __name__ == "__main__":
    demo_loop()
    step=0
    while True:
        step+=1
        # ... your training step here ...
        log_gpu_stats(writer, step)
        time.sleep(1)  # sample every second
    writer.close()

if __name__ == "__main__":
    demo_loop()
