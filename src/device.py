"""Central device selection and GPU diagnostics."""

import torch


def _probe_cuda_available() -> bool:
    """Return True only if CUDA is available and can allocate a tensor."""
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return False
        torch.zeros(1, device="cuda:0")
        return True
    except Exception:
        return False


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve auto, cpu, cuda, or a specific CUDA device."""

    requested = requested.strip().lower()

    if requested == "auto":
        return torch.device("cuda:0" if _probe_cuda_available() else "cpu")

    if requested == "cpu":
        return torch.device("cpu")

    if requested == "cuda":
        requested = "cuda:0"

    if requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but PyTorch cannot access CUDA.\n"
                f"PyTorch version: {torch.__version__}\n"
                f"Built-in CUDA runtime: {torch.version.cuda}\n"
                "Check your GPU driver and install a compatible "
                "CUDA-enabled PyTorch build."
            )

        device = torch.device(requested)
        index = device.index

        if index is None:
            index = 0

        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError(
                f"Invalid GPU index {index}. "
                f"Available GPUs: {torch.cuda.device_count()}"
            )

        return device

    raise ValueError(
        "Device must be 'auto', 'cpu', 'cuda', or 'cuda:N'."
    )


def print_device_report(
    device: torch.device,
    purpose: str = "PyTorch",
) -> None:
    """Print which device PyTorch can access and will use."""

    print(f"\n[{purpose}]")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Built-in CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Selected device: {device}")

    if device.type == "cuda":
        index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        properties = torch.cuda.get_device_properties(index)

        print(f"GPU name: {properties.name}")
        print(
            f"GPU memory: "
            f"{properties.total_memory / (1024 ** 3):.2f} GiB"
        )

    elif not torch.cuda.is_available():
        print(
            "Note: PyTorch cannot currently access CUDA. "
            "The neural network will use the CPU."
        )