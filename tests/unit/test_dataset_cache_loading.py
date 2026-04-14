from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bev_wan.configs.default import DataConfig


def _metadata_for(uuid_dir: Path) -> SimpleNamespace:
    video_paths = {name: uuid_dir / f"{name}.mp4" for name in ("front", "front_left", "front_right", "rear_left", "rear_right", "rear")}
    timestamp_paths = {
        name: uuid_dir / f"{name}.timestamps.parquet"
        for name in ("front", "front_left", "front_right", "rear_left", "rear_right", "rear")
    }
    return SimpleNamespace(
        uuid=uuid_dir.name,
        uuid_dir=uuid_dir,
        intrinsics_path=uuid_dir / "intrinsics.parquet",
        extrinsics_path=uuid_dir / "extrinsics.parquet",
        camera_video_paths=video_paths,
        camera_timestamp_paths=timestamp_paths,
    )


def test_dataset_reads_lidar_and_depth_from_cache(monkeypatch, tmp_path: Path, text_cache_root: Path):
    from bev_wan.training import dataset as dataset_module
    from bev_wan.training.dataset import SixCamBEVDataset

    uuid = "uuid-cache-test"
    uuid_dir = tmp_path / uuid
    uuid_dir.mkdir()

    lidar_cache_root = tmp_path / "lidar_bev_cache"
    lidar_cache_root.mkdir()
    depth_cache_root = tmp_path / "camera_depth_cache"
    depth_uuid_root = depth_cache_root / uuid
    depth_uuid_root.mkdir(parents=True)

    cached_bev = torch.full((8, 1, 200, 200), 7.0, dtype=torch.float32)
    torch.save(cached_bev, lidar_cache_root / f"{uuid}.pt")

    semantic_names = ("front", "front_left", "front_right", "rear_left", "rear_right", "rear")
    for index, semantic_name in enumerate(semantic_names):
        cached_depth = torch.full((8, 1, 384, 672), float(index + 1), dtype=torch.float16)
        torch.save(cached_depth, depth_uuid_root / f"{semantic_name}_depth.pt")

    monkeypatch.setattr(dataset_module, "discover_uuid_dirs", lambda _: [uuid_dir])
    monkeypatch.setattr(dataset_module, "filter_uuid_dirs", lambda dirs, allowlist: dirs)
    monkeypatch.setattr(dataset_module, "load_uuid_allowlist", lambda _: None)
    monkeypatch.setattr(dataset_module, "build_6cam_metadata", lambda _: _metadata_for(uuid_dir))
    monkeypatch.setattr(dataset_module, "read_timestamps", lambda _: list(range(8)))
    monkeypatch.setattr(dataset_module, "lidar_mid_timestamps", lambda _: list(range(8)))
    monkeypatch.setattr(dataset_module, "_raw_camera_intrinsics", lambda *args, **kwargs: {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0})
    monkeypatch.setattr(dataset_module, "_scaled_intrinsics", lambda intrinsics, output_size: {**intrinsics, "width": output_size[1], "height": output_size[0]})
    monkeypatch.setattr(dataset_module, "_sensor_to_vehicle", lambda *args, **kwargs: torch.eye(4).numpy())
    monkeypatch.setattr(
        dataset_module,
        "load_rgb_clip",
        lambda *args, **kwargs: torch.zeros(8, 3, 384, 672, dtype=torch.float32),
    )

    def _unexpected_depth(*args, **kwargs):
        raise AssertionError("depth projection should not be called when camera_lidar_depth_cache_root is configured")

    def _unexpected_bev(*args, **kwargs):
        raise AssertionError("lidar projection should not be called when lidar_bev_cache_root is configured")

    monkeypatch.setattr(dataset_module, "project_lidar_to_camera_depth", _unexpected_depth)
    monkeypatch.setattr(dataset_module, "project_lidar_index_to_bev", _unexpected_bev)
    monkeypatch.setattr(dataset_module.random, "randint", lambda a, b: 0)

    dataset = SixCamBEVDataset(
        config=DataConfig(
            data_root=tmp_path,
            lidar_bev_cache_root=lidar_cache_root,
            camera_lidar_depth_cache_root=depth_cache_root,
            text_emb_cache_root=text_cache_root,
            clip_length=8,
            output_size=(384, 672),
            max_items=1,
        )
    )
    sample = dataset[0]

    assert torch.equal(sample["lidar_bev_gt"], cached_bev)
    assert sample["all_depths"].dtype == torch.float32
    assert torch.allclose(sample["all_depths"][0], torch.full((8, 1, 384, 672), 1.0, dtype=torch.float32))
    assert torch.allclose(sample["all_depths"][5], torch.full((8, 1, 384, 672), 6.0, dtype=torch.float32))


def test_dataset_reads_trajcrafter_6view_depth_cache_payload(monkeypatch, tmp_path: Path, text_cache_root: Path):
    from bev_wan.training import dataset as dataset_module
    from bev_wan.training.dataset import SixCamBEVDataset

    uuid = "uuid-trajcrafter-cache"
    uuid_dir = tmp_path / uuid
    uuid_dir.mkdir()

    lidar_cache_root = tmp_path / "lidar_bev_cache"
    lidar_cache_root.mkdir()
    depth_cache_root = tmp_path / "trajcrafter_camera_depth_cache"
    depth_uuid_root = depth_cache_root / uuid
    depth_uuid_root.mkdir(parents=True)

    cached_bev = torch.full((4, 1, 200, 200), 7.0, dtype=torch.float32)
    torch.save(cached_bev, lidar_cache_root / f"{uuid}.pt")

    semantic_names = ("front", "front_left", "front_right", "rear_left", "rear_right", "rear")
    for index, semantic_name in enumerate(semantic_names):
        depth_sequence = torch.arange(6, dtype=torch.float32).reshape(6, 1, 1, 1) + float(index * 10)
        torch.save(
            {
                "uuid": uuid,
                "output_size": (1, 1),
                "source_indices": [0, 1, 2, 3, 4, 5],
                "lidar_indices": [100, 101, 102, 103, 104, 105],
                "depth_sequence": depth_sequence,
            },
            depth_uuid_root / f"{semantic_name}_depth.pt",
        )

    timestamp_map = {
        "front.timestamps.parquet": [10, 20, 30, 40, 50, 60],
        "front_left.timestamps.parquet": [0, 10, 20, 30, 40, 50],
        "front_right.timestamps.parquet": [0, 10, 20, 30, 40, 50],
        "rear_left.timestamps.parquet": [0, 10, 20, 30, 40, 50],
        "rear_right.timestamps.parquet": [0, 10, 20, 30, 40, 50],
        "rear.timestamps.parquet": [0, 10, 20, 30, 40, 50],
    }

    monkeypatch.setattr(dataset_module, "discover_uuid_dirs", lambda _: [uuid_dir])
    monkeypatch.setattr(dataset_module, "filter_uuid_dirs", lambda dirs, allowlist: dirs)
    monkeypatch.setattr(dataset_module, "load_uuid_allowlist", lambda _: None)
    monkeypatch.setattr(dataset_module, "build_6cam_metadata", lambda _: _metadata_for(uuid_dir))
    monkeypatch.setattr(dataset_module, "read_timestamps", lambda path: timestamp_map[path.name])
    monkeypatch.setattr(dataset_module, "lidar_mid_timestamps", lambda _: [10, 20, 30, 40, 50, 60])
    monkeypatch.setattr(dataset_module, "_raw_camera_intrinsics", lambda *args, **kwargs: {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0})
    monkeypatch.setattr(dataset_module, "_scaled_intrinsics", lambda intrinsics, output_size: {**intrinsics, "width": output_size[1], "height": output_size[0]})
    monkeypatch.setattr(dataset_module, "_sensor_to_vehicle", lambda *args, **kwargs: torch.eye(4).numpy())
    monkeypatch.setattr(
        dataset_module,
        "load_rgb_clip",
        lambda *args, **kwargs: torch.zeros(4, 3, 1, 1, dtype=torch.float32),
    )

    def _unexpected_depth(*args, **kwargs):
        raise AssertionError("depth projection should not be called when camera_lidar_depth_cache_root is configured")

    def _unexpected_bev(*args, **kwargs):
        raise AssertionError("lidar projection should not be called when lidar_bev_cache_root is configured")

    monkeypatch.setattr(dataset_module, "project_lidar_to_camera_depth", _unexpected_depth)
    monkeypatch.setattr(dataset_module, "project_lidar_index_to_bev", _unexpected_bev)
    monkeypatch.setattr(dataset_module.random, "randint", lambda a, b: 0)

    dataset = SixCamBEVDataset(
        config=DataConfig(
            data_root=tmp_path,
            lidar_bev_cache_root=lidar_cache_root,
            camera_lidar_depth_cache_root=depth_cache_root,
            text_emb_cache_root=text_cache_root,
            clip_length=4,
            output_size=(1, 1),
            max_items=1,
        )
    )
    sample = dataset[0]

    expected_front = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32).reshape(4, 1, 1, 1)
    expected_front_left = torch.tensor([11.0, 12.0, 13.0, 14.0], dtype=torch.float32).reshape(4, 1, 1, 1)

    assert torch.equal(sample["lidar_bev_gt"], cached_bev)
    assert torch.equal(sample["all_depths"][0], expected_front)
    assert torch.equal(sample["all_depths"][1], expected_front_left)


def test_dataset_samples_within_trajcrafter_cached_source_window(monkeypatch, tmp_path: Path, text_cache_root: Path):
    from bev_wan.training import dataset as dataset_module
    from bev_wan.training.dataset import SixCamBEVDataset

    uuid = "uuid-traj-window"
    uuid_dir = tmp_path / uuid
    uuid_dir.mkdir()

    lidar_cache_root = tmp_path / "lidar_bev_cache"
    lidar_cache_root.mkdir()
    depth_cache_root = tmp_path / "trajcrafter_camera_depth_cache"
    depth_uuid_root = depth_cache_root / uuid
    depth_uuid_root.mkdir(parents=True)

    torch.save(torch.full((4, 1, 200, 200), 7.0, dtype=torch.float32), lidar_cache_root / f"{uuid}.pt")

    semantic_names = ("front", "front_left", "front_right", "rear_left", "rear_right", "rear")
    for semantic_name in semantic_names:
        depth_sequence = torch.arange(6, dtype=torch.float32).reshape(6, 1, 1, 1)
        torch.save(
            {
                "uuid": uuid,
                "output_size": (1, 1),
                "source_indices": [200, 201, 202, 203, 204, 205],
                "lidar_indices": [70, 71, 72, 73, 74, 75],
                "depth_sequence": depth_sequence,
            },
            depth_uuid_root / f"{semantic_name}_depth.pt",
        )

    captured = {}

    monkeypatch.setattr(dataset_module, "discover_uuid_dirs", lambda _: [uuid_dir])
    monkeypatch.setattr(dataset_module, "filter_uuid_dirs", lambda dirs, allowlist: dirs)
    monkeypatch.setattr(dataset_module, "load_uuid_allowlist", lambda _: None)
    monkeypatch.setattr(dataset_module, "build_6cam_metadata", lambda _: _metadata_for(uuid_dir))
    monkeypatch.setattr(dataset_module, "read_timestamps", lambda _: list(range(600)))
    monkeypatch.setattr(dataset_module, "lidar_mid_timestamps", lambda _: list(range(600)))
    monkeypatch.setattr(dataset_module, "_raw_camera_intrinsics", lambda *args, **kwargs: {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0})
    monkeypatch.setattr(dataset_module, "_scaled_intrinsics", lambda intrinsics, output_size: {**intrinsics, "width": output_size[1], "height": output_size[0]})
    monkeypatch.setattr(dataset_module, "_sensor_to_vehicle", lambda *args, **kwargs: torch.eye(4).numpy())
    monkeypatch.setattr(
        dataset_module,
        "load_rgb_clip",
        lambda *args, **kwargs: torch.zeros(4, 3, 1, 1, dtype=torch.float32),
    )
    monkeypatch.setattr(dataset_module, "project_lidar_to_camera_depth", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected depth projection")))
    monkeypatch.setattr(dataset_module, "project_lidar_index_to_bev", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected bev projection")))

    def _choose(seq):
        captured["choices"] = list(seq)
        return seq[0]

    monkeypatch.setattr(dataset_module.random, "choice", _choose)

    dataset = SixCamBEVDataset(
        config=DataConfig(
            data_root=tmp_path,
            lidar_bev_cache_root=lidar_cache_root,
            camera_lidar_depth_cache_root=depth_cache_root,
            text_emb_cache_root=text_cache_root,
            clip_length=4,
            output_size=(1, 1),
            max_items=1,
        )
    )
    sample = dataset[0]

    assert captured["choices"] == [200, 201, 202]
    assert torch.equal(sample["all_depths"][0], torch.tensor([0.0, 1.0, 2.0, 3.0]).reshape(4, 1, 1, 1))


def test_dataset_raises_if_cache_file_missing(monkeypatch, tmp_path: Path, text_cache_root: Path):
    from bev_wan.training import dataset as dataset_module
    from bev_wan.training.dataset import SixCamBEVDataset

    uuid_dir = tmp_path / "uuid-missing-cache"
    uuid_dir.mkdir()

    monkeypatch.setattr(dataset_module, "discover_uuid_dirs", lambda _: [uuid_dir])
    monkeypatch.setattr(dataset_module, "filter_uuid_dirs", lambda dirs, allowlist: dirs)
    monkeypatch.setattr(dataset_module, "load_uuid_allowlist", lambda _: None)
    monkeypatch.setattr(dataset_module, "build_6cam_metadata", lambda _: _metadata_for(uuid_dir))
    monkeypatch.setattr(dataset_module, "read_timestamps", lambda _: list(range(8)))
    monkeypatch.setattr(dataset_module, "lidar_mid_timestamps", lambda _: list(range(8)))
    monkeypatch.setattr(
        dataset_module,
        "load_rgb_clip",
        lambda *args, **kwargs: torch.zeros(8, 3, 384, 672, dtype=torch.float32),
    )
    monkeypatch.setattr(dataset_module.random, "randint", lambda a, b: 0)

    dataset = SixCamBEVDataset(
        config=DataConfig(
            data_root=tmp_path,
            lidar_bev_cache_root=tmp_path / "lidar_bev_cache",
            camera_lidar_depth_cache_root=tmp_path / "camera_depth_cache",
            text_emb_cache_root=text_cache_root,
            clip_length=8,
            output_size=(384, 672),
            max_items=1,
        )
    )

    with pytest.raises(FileNotFoundError):
        _ = dataset[0]
