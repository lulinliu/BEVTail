from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from bev_wan.training.train import build_parser, build_training_config


def test_build_training_config_loads_yaml_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        """
data:
  data_root: /tmp/data-root
  text_emb_cache_root: /tmp/text-cache
  max_items: 8
run:
  output_dir: /tmp/output-root
  num_steps: 321
  save_every: 25
  preview_every: 10
  batch_size: 2
optim:
  learning_rate: 0.0002
""".strip()
        + "\n",
        encoding="utf-8",
    )

    args = build_parser().parse_args(["--config", str(config_path)])
    config = build_training_config(args)

    assert config.data.data_root == Path("/tmp/data-root")
    assert config.data.text_emb_cache_root == Path("/tmp/text-cache")
    assert config.data.max_items == 8
    assert config.run.output_dir == Path("/tmp/output-root")
    assert config.run.num_steps == 321
    assert config.run.save_every == 25
    assert config.run.preview_every == 10
    assert config.run.batch_size == 2
    assert config.optim.learning_rate == 0.0002


def test_build_training_config_cli_overrides_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        """
data:
  data_root: /tmp/data-root
  text_emb_cache_root: /tmp/text-cache
run:
  output_dir: /tmp/output-root
  num_steps: 321
  save_every: 25
  preview_every: 10
  batch_size: 2
optim:
  learning_rate: 0.0002
""".strip()
        + "\n",
        encoding="utf-8",
    )

    args = build_parser().parse_args(
        [
            "--config",
            str(config_path),
            "--output-dir",
            str(tmp_path / "override-out"),
            "--num-steps",
            "17",
            "--batch-size",
            "1",
            "--learning-rate",
            "5e-5",
        ]
    )
    config = build_training_config(args)

    assert config.run.output_dir == tmp_path / "override-out"
    assert config.run.num_steps == 17
    assert config.run.batch_size == 1
    assert config.optim.learning_rate == 5e-5
    assert config.data.data_root == Path("/tmp/data-root")


def test_production_yaml_matches_expected_shape() -> None:
    config_path = Path(__file__).resolve().parents[2] / "bev_wan" / "configs" / "wan14b_384x672.yaml"
    conf = OmegaConf.load(config_path)

    assert conf.data.output_size == [384, 672]
    assert conf.model.wan_inner_dim == 5120
    assert conf.run.batch_size == 1
    assert conf.run.num_steps == 40000
