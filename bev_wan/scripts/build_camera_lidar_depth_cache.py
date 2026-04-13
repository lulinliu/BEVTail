from __future__ import annotations

import argparse
from pathlib import Path

import torch

from bev_wan.data.depth_cache import build_all_camera_depth_tensors
from bev_wan.data.rig_parquet import SEMANTIC_CAMERA_ORDER, build_6cam_metadata, discover_uuid_dirs


def build_cache(
    data_root: Path,
    output_root: Path,
    output_size: tuple[int, int],
    max_uuids: int | None = None,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    uuid_dirs = discover_uuid_dirs(data_root)
    if max_uuids is not None:
        uuid_dirs = uuid_dirs[:max_uuids]
    for uuid_dir in uuid_dirs:
        metadata = build_6cam_metadata(uuid_dir)
        uuid_output_root = output_root / uuid_dir.name
        uuid_output_root.mkdir(parents=True, exist_ok=True)
        all_depths = build_all_camera_depth_tensors(
            uuid_dir,
            SEMANTIC_CAMERA_ORDER,
            output_size,
            intrinsics_path=metadata.intrinsics_path,
            extrinsics_path=metadata.extrinsics_path,
        )
        for semantic_name in SEMANTIC_CAMERA_ORDER:
            depth = all_depths[semantic_name]
            torch.save(depth.to(dtype=torch.float16), uuid_output_root / f"{semantic_name}_depth.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--max-uuids", type=int, default=None)
    args = parser.parse_args()
    build_cache(
        args.data_root,
        args.output_root,
        output_size=(args.height, args.width),
        max_uuids=args.max_uuids,
    )


if __name__ == "__main__":
    main()
