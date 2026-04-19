from __future__ import annotations

import argparse
from pathlib import Path

import torch

from bev_wan.data.rig_parquet import discover_uuid_dirs, filter_uuid_dirs, load_uuid_allowlist
from bev_wan.models.umt5_bridge import UMT5TextEncoder


PROMPT_PREFIX = (
    "First-person driving footage from a 6-camera surround rig with "
    "wide front, cross-left, cross-right, narrow rear-left, rear-right "
    "and rear-center cameras. "
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Precompute per-UUID umT5 embeddings from VL captions.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--text-cache-root", type=Path, required=True)
    parser.add_argument("--umt5-path", type=Path, required=True)
    parser.add_argument("--uuid-allowlist-json", type=Path, default=None)
    parser.add_argument("--max-uuids", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-length", type=int, default=512)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    allowlist = load_uuid_allowlist(args.uuid_allowlist_json)
    uuid_dirs = filter_uuid_dirs(discover_uuid_dirs(args.data_root), allowlist)
    if args.max_uuids is not None:
        uuid_dirs = uuid_dirs[: args.max_uuids]
    if not uuid_dirs:
        raise ValueError(f"no uuid dirs found under {args.data_root}")

    out_dir = args.text_cache_root / "per_uuid"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = args.umt5_path.parent / "google" / "umt5-xxl"
    encoder = UMT5TextEncoder(
        checkpoint_path=args.umt5_path,
        tokenizer_path=tokenizer_path,
        device=args.device,
    )

    for uuid_dir in uuid_dirs:
        uuid = uuid_dir.name
        out_path = out_dir / f"{uuid}.pt"
        if out_path.exists():
            continue
        caption_path = uuid_dir / "vlm_caption.txt"
        if not caption_path.exists():
            print(f"[precompute_per_uuid_text_emb] skipping {uuid}: missing {caption_path.name}")
            continue
        caption = " ".join(caption_path.read_text(encoding="utf-8").split())
        if not caption:
            caption = "daytime urban driving"
        prompt = PROMPT_PREFIX + caption
        emb, mask = encoder.encode([prompt], max_length=args.max_length)
        torch.save(
            {
                "emb": emb[0].cpu().to(torch.bfloat16),
                "mask": mask[0].cpu(),
                "attention_mask": mask[0].cpu(),
                "prompt": prompt,
            },
            out_path,
        )
        print(f"saved {uuid}: emb={tuple(emb[0].shape)} mask_sum={int(mask[0].sum().item())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
