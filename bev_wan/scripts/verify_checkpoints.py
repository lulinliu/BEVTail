from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path


EXPECTED_CHECKPOINT_DIRNAME = "Wan2.1-T2V-14B"
EXPECTED_FILES = (
    "config.json",
    "Wan2.1_VAE.pth",
    "models_t5_umt5-xxl-enc-bf16.pth",
)
SINGLE_FILE_TRANSFORMER = "diffusion_pytorch_model.safetensors"
SHARDED_INDEX_FILE = "diffusion_pytorch_model.safetensors.index.json"


@dataclass(frozen=True)
class CheckpointSummary:
    checkpoint_dir: Path
    required_files: dict[str, Path | list[Path]]
    transformer_dim: int
    transformer_layers: int
    transformer_heads: int
    patch_size: tuple[int, int, int]
    vae_stride: tuple[int, int, int]
    vae_channels: int
    text_dim: int


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _extract_literal(source_path: Path, pattern: str) -> int | tuple[int, ...]:
    match = re.search(pattern, source_path.read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise ValueError(f"Could not find pattern {pattern!r} in {source_path}")
    return ast.literal_eval(match.group(1))


def _load_wan_source_constants() -> dict[str, int | tuple[int, ...]]:
    wan_root = _repo_root() / "Wan2.1" / "wan"
    t2v_config = wan_root / "configs" / "wan_t2v_14B.py"
    model_file = wan_root / "modules" / "model.py"

    return {
        "transformer_dim": int(_extract_literal(t2v_config, r"t2v_14B\.dim = ([^\n]+)")),
        "transformer_layers": int(_extract_literal(t2v_config, r"t2v_14B\.num_layers = ([^\n]+)")),
        "transformer_heads": int(_extract_literal(t2v_config, r"t2v_14B\.num_heads = ([^\n]+)")),
        "patch_size": tuple(_extract_literal(t2v_config, r"t2v_14B\.patch_size = ([^\n]+)")),
        "vae_stride": tuple(_extract_literal(t2v_config, r"t2v_14B\.vae_stride = ([^\n]+)")),
        "vae_channels": int(_extract_literal(model_file, r"in_dim=([^,\n]+)")),
        "text_dim": int(_extract_literal(model_file, r"text_dim=([^,\n]+)")),
    }


def inspect_checkpoint_dir(checkpoint_dir: Path) -> CheckpointSummary:
    checkpoint_dir = checkpoint_dir.resolve()
    missing = [name for name in EXPECTED_FILES if not (checkpoint_dir / name).exists()]
    if missing:
        missing_str = ", ".join(missing)
        raise FileNotFoundError(f"Missing required checkpoint files in {checkpoint_dir}: {missing_str}")

    transformer_single = checkpoint_dir / SINGLE_FILE_TRANSFORMER
    transformer_index = checkpoint_dir / SHARDED_INDEX_FILE
    shard_paths = sorted(checkpoint_dir.glob("diffusion_pytorch_model-*.safetensors"))

    if transformer_single.exists():
        transformer_files: dict[str, Path | list[Path]] = {
            SINGLE_FILE_TRANSFORMER: transformer_single,
        }
    elif transformer_index.exists() and shard_paths:
        transformer_files = {
            SHARDED_INDEX_FILE: transformer_index,
            "diffusion_shards": shard_paths,
        }
    else:
        raise FileNotFoundError(
            "Missing transformer weights: expected either "
            f"{SINGLE_FILE_TRANSFORMER} or {SHARDED_INDEX_FILE} plus shard files in {checkpoint_dir}"
        )

    required_files: dict[str, Path | list[Path]] = {
        name: checkpoint_dir / name for name in EXPECTED_FILES
    }
    required_files.update(transformer_files)
    with required_files["config.json"].open("r", encoding="utf-8") as handle:
        json.load(handle)
    constants = _load_wan_source_constants()
    return CheckpointSummary(
        checkpoint_dir=checkpoint_dir,
        required_files=required_files,
        transformer_dim=int(constants["transformer_dim"]),
        transformer_layers=int(constants["transformer_layers"]),
        transformer_heads=int(constants["transformer_heads"]),
        patch_size=tuple(int(v) for v in constants["patch_size"]),
        vae_stride=tuple(int(v) for v in constants["vae_stride"]),
        vae_channels=int(constants["vae_channels"]),
        text_dim=int(constants["text_dim"]),
    )


def format_summary(summary: CheckpointSummary) -> str:
    lines = [
        f"checkpoint_dir={summary.checkpoint_dir}",
        "required_files:",
    ]
    for name, path in summary.required_files.items():
        if isinstance(path, list):
            lines.append(f"  - {name}:")
            lines.extend(f"    * {item}" for item in path)
        else:
            lines.append(f"  - {name}: {path}")
    lines.extend(
        [
            f"transformer_dim={summary.transformer_dim}",
            f"transformer_layers={summary.transformer_layers}",
            f"transformer_heads={summary.transformer_heads}",
            f"patch_size={summary.patch_size}",
            f"vae_stride={summary.vae_stride}",
            f"vae_channels={summary.vae_channels}",
            f"text_dim={summary.text_dim}",
        ]
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify Wan2.1 checkpoint layout for BEV_WAN.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=_repo_root() / "checkpoints" / EXPECTED_CHECKPOINT_DIRNAME,
        help="Path to the Wan2.1 T2V 14B checkpoint directory.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        import torch
    except Exception:
        torch = None
    if torch is None or not torch.cuda.is_available():
        print("skipped: no cuda")
        return 0
    summary = inspect_checkpoint_dir(args.checkpoint_dir)
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
