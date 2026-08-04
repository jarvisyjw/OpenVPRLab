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
        "total_iters": 5590,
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
