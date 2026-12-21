from pathlib import Path

from argparser import parse_args


def test_benchmark_config_inheritance_and_probe_override():
    config = parse_args(
        [
            "--config",
            str(Path("config/benchmark/dinov2_vitb.yaml")),
            "--probe",
            "boq",
            "--devices",
            "0,1",
        ]
    )
    assert config["backbone"]["class"] == "DinoV2"
    assert config["aggregator"]["class"] == "BoQ"
    assert config["aggregator"]["params"]["in_channels"] is None
    assert config["runtime"]["devices"] == [0, 1]
    assert config["trainer"]["cross_device_batch"] is True
    assert config["trainer"]["lr"] == 6e-5
    assert config["trainer"]["wd"] == 9.5e-9
    assert config["trainer"]["lr_sched"] == "linear"
    assert config["trainer"]["lr_sched_args"] == {
        "start_factor": 1.0,
        "end_factor": 0.2,
        "total_iters": "auto",
    }


def test_cli_lifecycle_overrides():
    config = parse_args(
        [
            "--config",
            "config/benchmark/dinov3.yaml",
            "--mode",
            "infer",
            "--weights",
            "model.ckpt",
            "--input",
            "images",
            "--output",
            "features.npz",
        ]
    )
    assert config["mode"] == "infer"
    assert config["checkpoint"]["weights"] == "model.ckpt"
    assert config["inference"]["input"] == "images"
    assert config["inference"]["output"] == "features.npz"


def test_mast3r_adapter_config_and_cli_rank_override():
    config = parse_args(
        [
            "--config",
            "config/benchmark/mast3r_adapter.yaml",
            "--adapter-rank",
            "64",
            "--adapter-dropout",
            "0.1",
        ]
    )

    assert config["backbone"]["class"] == "MASt3REncoder"
    assert config["backbone"]["params"]["num_unfrozen_blocks"] == 0
    assert config["backbone"]["params"]["adapter_rank"] == 64
    assert config["backbone"]["params"]["adapter_dropout"] == 0.1


def test_mast3r_dual_lora_config_and_cli_rank_override():
    config = parse_args(
        [
            "--config",
            "config/benchmark/mast3r_dual_lora.yaml",
            "--lora-rank",
            "16",
            "--lora-dropout",
            "0.1",
        ]
    )

    assert config["backbone"]["class"] == "DualPathLoRAMASt3REncoder"
    assert config["backbone"]["params"]["num_unfrozen_blocks"] == 0
    assert config["backbone"]["params"]["lora_rank"] == 16
    assert config["backbone"]["params"]["lora_alpha"] == 32
    assert config["backbone"]["params"]["lora_dropout"] == 0.1
