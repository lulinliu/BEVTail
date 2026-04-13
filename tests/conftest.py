from __future__ import annotations

from pathlib import Path

import pytest
import torch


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
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def has_cuda() -> bool:
    return torch.cuda.is_available()


@pytest.fixture(scope="session")
def real_data_root() -> Path:
    return Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid")


@pytest.fixture(scope="session")
def sample_uuid() -> str:
    return "0019ded5-41bf-48da-9f66-0e46e31e234e"


@pytest.fixture(scope="session")
def sample_uuid_dir(real_data_root: Path, sample_uuid: str) -> Path:
    return real_data_root / sample_uuid


@pytest.fixture
def text_cache_root(tmp_path: Path) -> Path:
    root = tmp_path / "text_cache"
    root.mkdir()
    torch.save(
        {
            "emb": torch.zeros(256, 4096, dtype=torch.bfloat16),
            "mask": torch.ones(256, dtype=torch.bool),
        },
        root / "default.pt",
    )
    return root


@pytest.fixture
def synthetic_batch(device):
    batch_size, frames = 1, 4
    height, width = 96, 168
    return {
        "all_frames": torch.rand(batch_size, 6, frames, 3, height, width, device=device),
        "all_depths": torch.rand(batch_size, 6, frames, 1, height, width, device=device) * 50.0,
        "all_intrinsics": torch.eye(3, device=device).view(1, 1, 3, 3).expand(batch_size, 6, 3, 3).clone(),
        "all_extrinsics": torch.eye(4, device=device).view(1, 1, 4, 4).expand(batch_size, 6, 4, 4).clone(),
        "target_frames": torch.rand(batch_size, 5, frames, 3, height, width, device=device),
        "target_intrinsics": torch.eye(3, device=device).view(1, 1, 3, 3).expand(batch_size, 5, 3, 3).clone(),
        "target_extrinsics": torch.eye(4, device=device).view(1, 1, 4, 4).expand(batch_size, 5, 4, 4).clone(),
        "lidar_bev_gt": torch.rand(batch_size, frames, 1, 200, 200, device=device),
        "text_emb": torch.randn(batch_size, 256, 4096, device=device, dtype=torch.bfloat16),
        "text_attention_mask": torch.ones(batch_size, 256, device=device, dtype=torch.bool),
        "uuid": ["test_uuid_0"],
    }
