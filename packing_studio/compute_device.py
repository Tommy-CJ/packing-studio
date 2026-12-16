from functools import lru_cache


@lru_cache(maxsize=1)
def torch_accelerator():
    try:
        import torch

        for name in ('cuda', 'xpu'):
            backend = getattr(torch, name, None)
            if backend is not None and backend.is_available():
                return torch, torch.device(name, backend.current_device())
    except (ImportError, OSError, RuntimeError):
        pass
    return None, None
