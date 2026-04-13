from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Placeholder batch inference entrypoint for Phase 8.")
    parser.add_argument("--checkpoint", type=str, required=False)
    parser.add_argument("--num-steps", type=int, default=20)
    args = parser.parse_args()
    print(
        "batch_infer placeholder: components/dataset assembly is project-specific; "
        f"requested checkpoint={args.checkpoint!r}, num_steps={args.num_steps}"
    )


if __name__ == "__main__":
    main()
