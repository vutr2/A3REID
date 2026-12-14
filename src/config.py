import copy
from pathlib import Path

import yaml

from src.utils import resolve_path

REQUIRED_KEYS = {
    "detector": ["model", "confidence", "iou_threshold", "imgsz", "classes"],
    "tracker": ["config"],
}


def load_yaml(yaml_path: str | Path) -> dict:
    path = resolve_path(yaml_path)

    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping, got {type(data).__name__}: {path}")
    return data


def save_yaml(data: dict, output_path: str | Path) -> None:
    path = Path(output_path)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)


def merge_dicts(base: dict, override: dict) -> dict:
    # Nested dicts are merged key by key, every other value is replaced
    merged = copy.deepcopy(base)

    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def validate_config(config: dict) -> None:
    if not config.get("name"):
        raise ValueError("Config must have a name")

    for section, keys in REQUIRED_KEYS.items():
        if section not in config:
            raise ValueError(f"Config '{config['name']}' is missing section: {section}")

        for key in keys:
            if key not in config[section]:
                raise ValueError(f"Config '{config['name']}' is missing key: {section}.{key}")

    if not 0.0 <= config["detector"]["confidence"] <= 1.0:
        raise ValueError(f"detector.confidence must be in [0, 1], got {config['detector']['confidence']}")

    if not 0.0 <= config["detector"]["iou_threshold"] <= 1.0:
        raise ValueError(f"detector.iou_threshold must be in [0, 1], got {config['detector']['iou_threshold']}")

    if type(config["detector"]["imgsz"]) is not int or config["detector"]["imgsz"] <= 0:
        raise ValueError(f"detector.imgsz must be a positive integer, got {config['detector']['imgsz']}")


def load_config(config_path: str | Path, overrides: dict | None = None) -> dict:
    config = load_yaml(config_path)

    if overrides:
        config = merge_dicts(config, overrides)

    config.setdefault("seed", 0)
    config.setdefault("device", "auto")
    config["tracker"].setdefault("overrides", {})

    validate_config(config)
    return config


def load_experiments(experiments_path: str | Path) -> list[dict]:
    data = load_yaml(experiments_path)

    if "base" not in data or "experiments" not in data:
        raise ValueError(f"Experiments file must have 'base' and 'experiments': {experiments_path}")

    configs = []
    for experiment in data["experiments"]:
        overrides = merge_dicts(experiment.get("overrides", {}), {"name": experiment["name"]})
        config = load_config(data["base"], overrides)
        config["description"] = experiment.get("description", "")
        configs.append(config)

    names = [config["name"] for config in configs]
    if len(names) != len(set(names)):
        raise ValueError(f"Experiment names must be unique, got {names}")
    return configs


def load_dataset(dataset_path: str | Path = "configs/dataset.yaml") -> dict:
    dataset = load_yaml(dataset_path)

    if "videos" not in dataset or not dataset["videos"]:
        raise ValueError(f"Dataset config must list videos: {dataset_path}")
    return dataset


def get_video_path(dataset: dict, video_name: str) -> Path:
    if video_name not in dataset["videos"]:
        raise ValueError(f"Unknown video '{video_name}', available: {list(dataset['videos'])}")

    return resolve_path(dataset["videos_dir"]) / dataset["videos"][video_name]["file"]


def get_gt_path(dataset: dict, video_name: str) -> Path:
    if video_name not in dataset["videos"]:
        raise ValueError(f"Unknown video '{video_name}', available: {list(dataset['videos'])}")

    split = dataset["videos"][video_name]["split"]
    return resolve_path(dataset["annotations_dir"]) / split / video_name / "gt.txt"
