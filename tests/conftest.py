import importlib.util
import os


# Configure deterministic CUDA linear algebra before test collection imports torch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def pytest_sessionstart(session):
    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.set_num_threads(2)
