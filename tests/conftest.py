from __future__ import annotations

from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "requires_gpu: test needs CUDA")
    config.addinivalue_line("markers", "requires_wan_checkpoints: test needs real Wan2.1 weights")
    config.addinivalue_line("markers", "requires_real_data: test needs data_ft dataset")
    config.addinivalue_line("markers", "slow: test > 60s")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def checkpoint_dir(repo_root: Path) -> Path:
    return repo_root / "checkpoints" / "Wan2.1-T2V-14B"


@pytest.fixture(scope="session")
def vae_checkpoint_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "Wan2.1_VAE.pth"


@pytest.fixture(scope="session")
def umt5_checkpoint_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "models_t5_umt5-xxl-enc-bf16.pth"


@pytest.fixture(scope="session")
def umt5_tokenizer_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "google" / "umt5-xxl"


@pytest.fixture(scope="session")
def device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def has_cuda() -> bool:
    import torch

    return torch.cuda.is_available()
