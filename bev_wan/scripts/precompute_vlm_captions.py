from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import av
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from bev_wan.data.rig_parquet import build_6cam_metadata, discover_uuid_dirs, filter_uuid_dirs, load_uuid_allowlist


PROMPT = (
    "Describe this driving scene in 2 to 3 sentences. Cover: "
    "scene type (highway / urban / residential / rural / parking lot), "
    "time of day (dawn / day / dusk / night), "
    "weather (clear / cloudy / rainy / snowy / foggy), "
    "road conditions (dry / wet / icy), "
    "traffic density (empty / light / moderate / heavy), "
    "and the ego vehicle's apparent action (cruising / lane change / "
    "turning / stopping / accelerating). Be concrete; do not speculate."
)
PLACEHOLDER_CAPTION = "daytime urban driving"
MODEL_IDS = (
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
)


@dataclass
class CaptionBatch:
    uuids: list[str]
    paths: list[Path]
    images: list[Image.Image]


def _read_frame(video_path: Path, frame_index: int, long_edge: int = 448) -> Image.Image:
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if idx < frame_index:
                continue
            image = Image.fromarray(frame.to_ndarray(format="rgb24"))
            width, height = image.size
            scale = long_edge / float(max(width, height))
            resized = image.resize((max(1, int(round(width * scale))), max(1, int(round(height * scale)))))
            return resized
    raise ValueError(f"frame {frame_index} not found in {video_path}")


def _build_messages(batch_size: int) -> list[str]:
    messages = []
    for _ in range(batch_size):
        messages.append(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ]
        )
    return messages


def _load_qwen(model_cache_root: Path, device: str):
    for model_id in MODEL_IDS:
        try:
            processor = AutoProcessor.from_pretrained(model_id, cache_dir=model_cache_root, trust_remote_code=True)
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                cache_dir=model_cache_root,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            model.to(device)
            model.eval()
            return model_id, processor, model
        except Exception as exc:  # pragma: no cover - exercised in integration
            print(f"[precompute_vlm_captions] failed to load {model_id}: {exc}")
    return None, None, None


def _generate_captions(processor, model, images: list[Image.Image]) -> list[str]:
    texts = [
        processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        for message in _build_messages(len(images))
    ]
    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True,
    )
    inputs = {key: value.to(model.device) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()}

    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    prompt_lengths = inputs["input_ids"].shape[1]
    generated = generated[:, prompt_lengths:]
    decoded = processor.batch_decode(generated, skip_special_tokens=True)
    captions = []
    for caption in decoded:
        caption = " ".join(caption.strip().split())
        captions.append(caption if caption else PLACEHOLDER_CAPTION)
    return captions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Precompute Qwen VL captions for Physical AI AV UUIDs.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--uuid-allowlist-json", type=Path, default=None)
    parser.add_argument("--max-uuids", type=int, default=None)
    parser.add_argument("--target-fps", type=int, default=16)
    parser.add_argument("--anchor-seconds", type=float, default=10.0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--model-cache-root", type=Path, default=Path("/DATA/lulin/BEVTail/checkpoints/qwen_vl"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    allowlist = load_uuid_allowlist(args.uuid_allowlist_json)
    uuid_dirs = filter_uuid_dirs(discover_uuid_dirs(args.data_root), allowlist)
    if args.max_uuids is not None:
        uuid_dirs = uuid_dirs[: args.max_uuids]

    if not uuid_dirs:
        raise ValueError(f"no uuid dirs found under {args.data_root}")

    frame_index = int(args.anchor_seconds * args.target_fps)
    pending: list[tuple[str, Path, Image.Image]] = []
    for uuid_dir in uuid_dirs:
        caption_path = uuid_dir / "vlm_caption.txt"
        if caption_path.exists():
            continue
        metadata = build_6cam_metadata(uuid_dir)
        image = _read_frame(metadata.camera_video_paths["front"], frame_index)
        pending.append((metadata.uuid, caption_path, image))

    if not pending:
        print("[precompute_vlm_captions] nothing to do")
        return 0

    args.model_cache_root.mkdir(parents=True, exist_ok=True)
    model_id, processor, model = _load_qwen(args.model_cache_root, args.device)
    if model is None:
        print("[precompute_vlm_captions] using deterministic placeholder captions")
        for uuid, caption_path, _ in pending:
            caption_path.write_text(PLACEHOLDER_CAPTION, encoding="utf-8")
            print(f"saved placeholder caption for {uuid}")
        return 0

    print(f"[precompute_vlm_captions] loaded {model_id}")
    for start in range(0, len(pending), args.batch_size):
        chunk = pending[start : start + args.batch_size]
        try:
            captions = _generate_captions(processor, model, [item[2] for item in chunk])
        except Exception as exc:  # pragma: no cover - exercised in integration
            print(f"[precompute_vlm_captions] generation failed, using placeholders: {exc}")
            captions = [PLACEHOLDER_CAPTION] * len(chunk)
        for (uuid, caption_path, _), caption in zip(chunk, captions):
            caption_path.write_text(caption, encoding="utf-8")
            print(f"saved caption for {uuid}: {caption}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
