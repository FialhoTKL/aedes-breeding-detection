"""Class list loading. The order in data/classes.txt defines the class IDs and must never change.

configs/classes.yaml lists the *active* classes: the ones the model is trained on, detects and reports.
Labels of inactive classes stay in the files (IDs unchanged) and are treated as background in training.
"""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASSES_FILE = PROJECT_ROOT / "data" / "classes.txt"
ACTIVE_FILE = PROJECT_ROOT / "configs" / "classes.yaml"


def load_classes(path: str | Path = CLASSES_FILE) -> list[str]:
    """Return class names in ID order, ignoring blank lines and comments."""
    names = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name:
            names.append(name)
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate class names in {path}")
    return names


def class_map(path: str | Path = CLASSES_FILE) -> dict[int, str]:
    """Return {class_id: class_name}."""
    return dict(enumerate(load_classes(path)))


def active_class_ids(path: str | Path = ACTIVE_FILE, classes_file: str | Path = CLASSES_FILE) -> list[int]:
    """IDs (from data/classes.txt) of the active classes in configs/classes.yaml, in ID order."""
    names = load_classes(classes_file)
    active = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["active"]
    unknown = set(active) - set(names)
    if unknown:
        raise ValueError(f"{path}: unknown classes {sorted(unknown)}")
    return sorted(names.index(c) for c in active)


def active_classes(path: str | Path = ACTIVE_FILE, classes_file: str | Path = CLASSES_FILE) -> list[str]:
    """Names of the active classes, in ID order."""
    names = load_classes(classes_file)
    return [names[i] for i in active_class_ids(path, classes_file)]
