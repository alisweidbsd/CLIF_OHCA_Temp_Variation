"""Sensitivity-run settings: defaults keep the study's behaviour; overrides redirect outputs."""

import json

import pytest

from utils.config import ENV_CONFIG_OVERRIDES, ENV_CONFIG_PATH, PROJECT_ROOT, load_config

BASE = {
    "site_name": "TEST", "timezone": "America/Chicago", "cohort_mode": "synthetic_standin",
    "include_osh_transfers": False, "require_imv_primary": True, "temp_c_bounds": [30, 44],
    "fever_threshold_c": 37.7, "landmark_hours": [24, 72], "bootstrap_reps": 10, "seed": 1,
}


@pytest.fixture
def cfg_file(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_CONFIG_PATH, raising=False)
    monkeypatch.delenv(ENV_CONFIG_OVERRIDES, raising=False)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(BASE | {"data_directory": str(tmp_path)}))
    return path


def test_defaults_match_the_study(cfg_file):
    cfg = load_config(cfg_file)
    assert cfg.ttm_proxy_window_h == 48 and cfg.ttm_window_label == "0–48 h"
    assert cfg.fever_inclusive and cfg.fever_label == "≥ 37.7 °C"     # study rule: a reading at or above
    assert cfg.final_root == PROJECT_ROOT / "output" / "synthetic_demo" / "final"
    assert cfg.final_dir == cfg.final_root / "00-10_main_study"
    assert cfg.for_part("12").final_dir == cfg.final_root / "12_fever_by_year"
    assert cfg.intermediate_dir == PROJECT_ROOT / "output" / "synthetic_demo" / "intermediate"


def test_overrides_set_window_threshold_and_folders(cfg_file, tmp_path):
    cfg = load_config(cfg_file, overrides={
        "ttm_proxy_window_h": 24, "fever_threshold_c": 38.0, "fever_inclusive": True,
        "final_dir": str(tmp_path / "final"), "intermediate_dir": str(tmp_path / "inter"),
    })
    assert (cfg.ttm_proxy_window_h, cfg.fever_threshold_c) == (24, 38.0)
    assert cfg.fever_label == "≥ 38 °C"
    assert cfg.ttm_window_label == "0–24 h"
    assert cfg.final_root == tmp_path / "final" and cfg.final_dir.is_dir()
    assert cfg.final_dir == tmp_path / "final" / "00-10_main_study"
    assert cfg.intermediate_dir == tmp_path / "inter" and cfg.intermediate_dir.is_dir()
    assert cfg.public_settings()["ttm_proxy_window_h"] == 24


def test_km_sustained_proxy_is_on_for_the_study_and_can_be_turned_off(cfg_file):
    cfg = load_config(cfg_file)
    assert cfg.km_sustained_proxy and cfg.public_settings()["km_sustained_proxy"] is True
    cfg = load_config(cfg_file, overrides={"km_sustained_proxy": False})
    assert not cfg.km_sustained_proxy
    assert "km_sustained_proxy" not in cfg.public_settings()  # off = left out of the manifest, as before the setting


def test_relative_folder_is_under_project_root(cfg_file):
    cfg = load_config(cfg_file, overrides={"final_dir": "x/y"})
    assert cfg.final_dir_override == PROJECT_ROOT / "x" / "y"


def test_environment_variables(cfg_file, monkeypatch):
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg_file))
    monkeypatch.setenv(ENV_CONFIG_OVERRIDES, json.dumps({"ttm_proxy_window_h": 12}))
    cfg = load_config()
    assert cfg.site_name == "TEST" and cfg.ttm_proxy_window_h == 12
    # explicit overrides win over the environment
    assert load_config(overrides={"ttm_proxy_window_h": 48}).ttm_proxy_window_h == 48


def test_missing_env_config_file_fails_instead_of_falling_back(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_CONFIG_PATH, str(tmp_path / "nope.json"))
    with pytest.raises(FileNotFoundError):
        load_config()


@pytest.mark.parametrize("hours", [5, 73])
def test_window_out_of_range(cfg_file, hours):
    with pytest.raises(ValueError, match="ttm_proxy_window_h"):
        load_config(cfg_file, overrides={"ttm_proxy_window_h": hours})
