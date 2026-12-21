from scripts.smoke_test_backbones import available_backbones, build_command, parse_args


def test_smoke_defaults_cover_current_configs():
    backbones = available_backbones()
    assert "dinov2_vitb" in backbones
    assert "depth_anything_v2_vitb14" in backbones
    assert "moge2_vitb14" in backbones
    assert "pi3" in backbones
    assert "vggt_omega" in backbones
    assert "mast3r_dual_lora" in backbones


def test_smoke_command_runs_one_small_dev_batch():
    args = parse_args(["--backbones", "dinov2_vitb", "--devices", "0,1"])
    command = build_command("dinov2_vitb", args)
    assert command[command.index("--batch_size") + 1] == "2"
    assert command[command.index("--img_per_place") + 1] == "2"
    assert command[command.index("--devices") + 1] == "0,1"
    assert "--dev" in command
