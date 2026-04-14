from __future__ import annotations

import subprocess
from pathlib import Path


def test_launch_training_dry_run_single_node_ddp(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "bev_wan" / "scripts" / "launch_training.sh"
    config_path = repo_root / "bev_wan" / "configs" / "wan14b_384x672.yaml"

    result = subprocess.run(
        [
            "bash",
            str(script_path),
            "--dry-run",
            "--launcher",
            "ddp-single-node",
            "--run-name",
            "phase10_ddp8_test",
            "--config",
            str(config_path),
            "--num-steps",
            "5000",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=repo_root,
    )

    assert result.returncode == 0, result.stderr
    assert "slurm/train_ddp_8gpu.sbatch" in result.stdout
    assert "RUN_NAME=phase10_ddp8_test" in result.stdout
    assert "NUM_STEPS=5000" in result.stdout


def test_launch_training_dry_run_multi_node_ddp(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "bev_wan" / "scripts" / "launch_training.sh"
    config_path = repo_root / "bev_wan" / "configs" / "wan14b_384x672.yaml"

    result = subprocess.run(
        [
            "bash",
            str(script_path),
            "--dry-run",
            "--launcher",
            "ddp-multi-node",
            "--run-name",
            "phase10_ddp16_test",
            "--config",
            str(config_path),
            "--num-steps",
            "40000",
            "--nodes",
            "2",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=repo_root,
    )

    assert result.returncode == 0, result.stderr
    assert "slurm/train_ddp_multinode.sbatch" in result.stdout
    assert "RUN_NAME=phase10_ddp16_test" in result.stdout
    assert "NUM_NODES=2" in result.stdout


def test_launch_training_dry_run_128gpu_ddp(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "bev_wan" / "scripts" / "launch_training.sh"
    config_path = repo_root / "bev_wan" / "configs" / "wan14b_384x672.yaml"

    result = subprocess.run(
        [
            "bash",
            str(script_path),
            "--dry-run",
            "--launcher",
            "ddp-128gpu",
            "--run-name",
            "phase10_ddp128_test",
            "--config",
            str(config_path),
            "--num-steps",
            "20000",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=repo_root,
    )

    assert result.returncode == 0, result.stderr
    assert "slurm/train_ddp_128gpu.sbatch" in result.stdout
    assert "RUN_NAME=phase10_ddp128_test" in result.stdout
    assert "NUM_STEPS=20000" in result.stdout
    assert "NUM_NODES=16" in result.stdout
