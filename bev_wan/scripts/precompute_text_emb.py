from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from bev_wan.models.umt5_bridge import UMT5TextEncoder


DEFAULT_PROMPTS = {
    "default": "driving scene from a 6-camera rig, daytime, urban environment",
    "rainy": "driving scene from a 6-camera rig, rainy weather, wet roads",
    "night": "driving scene from a 6-camera rig, nighttime, street lights",
    "highway": "driving scene from a 6-camera rig, highway driving, high speed",
    "null": "",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Precompute cached umT5 embeddings for BEV_WAN.")
    parser.add_argument("--umt5-path", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prompts-json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-length", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    prompts = dict(DEFAULT_PROMPTS)
    if args.prompts_json is not None:
        prompts.update(json.loads(args.prompts_json.read_text(encoding="utf-8")))

    encoder = UMT5TextEncoder(
        checkpoint_path=args.umt5_path,
        tokenizer_path=args.tokenizer_path,
        device=args.device,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for name, prompt in prompts.items():
        emb, mask = encoder.encode([prompt], max_length=args.max_length)
        torch.save(
            {
                "emb": emb[0].cpu().to(torch.bfloat16),
                "mask": mask[0].cpu(),
                "attention_mask": mask[0].cpu(),
                "prompt": prompt,
            },
            args.out_dir / f"{name}.pt",
        )
        print(f"saved {name}: {tuple(emb.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
