import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r56_single_var_run import arm_config, cap_rows

R50 = Path(__file__).resolve().parents[1] / "checkpoints/r50_3ep_20261103/train.yaml"
CFG = {"learning_rate": 1e-4, "lora": {"enable_lm": True, "enable_dit": True, "enable_proj": False,
                                       "r": 64, "alpha": 64, "dropout": 0.05}}


@pytest.mark.parametrize("arm", ["rank32", "maxdur12", "mlp"])
def test_each_arm_changes_only_its_variable(arm):
    out = arm_config(CFG, arm)
    assert out["learning_rate"] == CFG["learning_rate"] and CFG["lora"]["r"] == 64  # input untouched
    diff = {k for k in out["lora"] if out["lora"][k] != CFG["lora"].get(k)}
    assert diff == {"rank32": {"r", "alpha"}, "maxdur12": set(),
                    "mlp": {"target_modules_lm", "target_modules_dit"}}[arm]
    if arm == "mlp":
        assert out["lora"]["target_modules_dit"][-3:] == ["gate_proj", "up_proj", "down_proj"]


def test_unknown_arm_rejected():
    with pytest.raises(ValueError):
        arm_config(CFG, "rank16")


@pytest.mark.skipif(not R50.exists(), reason="local r50 backup absent")
def test_real_r50_yaml_is_compatible():
    assert arm_config(yaml.safe_load(R50.read_text()), "rank32")["lora"]["r"] == 32


def test_cap_rows_keeps_boundary_and_reports_lost_hours():
    rows = [{"lang": "id", "duration": 12.0}, {"lang": "id", "duration": 18.0}, {"lang": "th", "duration": 3.0}]
    kept, lost = cap_rows(rows)
    assert [r["duration"] for r in kept] == [12.0, 3.0]
    assert lost == {"id": 0.005}
