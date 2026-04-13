from __future__ import annotations

import argparse
from pathlib import Path

import torch

from bev_wan.data.lidar_bev_projection import build_lidar_bev_tensor
from bev_wan.data.rig_parquet import discover_uuid_dirs


def build_cache(data_root: Path, output_root: Path, max_uuids: int | None = None) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    uuid_dirs = discover_uuid_dirs(data_root)
    if max_uuids is not None:
        uuid_dirs = uuid_dirs[:max_uuids]
    for uuid_dir in uuid_dirs:
        torch.save(build_lidar_bev_tensor(uuid_dir), output_root / f"{uuid_dir.name}.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-uuids", type=int, default=None)
    args = parser.parse_args()
    build_cache(args.data_root, args.output_root, max_uuids=args.max_uuids)


if __name__ == "__main__":
    main()
