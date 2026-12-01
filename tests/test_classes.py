import pytest
import yaml

from aedes.classes import PROJECT_ROOT, active_class_ids, active_classes, class_map, load_classes

EXPECTED = ["pool", "tire", "water_tank", "tarp", "trash"]


def test_class_order_is_fixed():
    # Reordering classes invalidates every existing label; new classes may only be appended.
    assert load_classes()[: len(EXPECTED)] == EXPECTED


def test_class_map_ids():
    assert class_map()[0] == "pool"
    assert class_map()[3] == "tarp"


def test_dataset_config_matches_classes_file():
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["names"] == class_map()


def test_active_classes_are_a_subset_with_original_ids(tmp_path):
    assert set(active_classes()) <= set(EXPECTED)
    assert [EXPECTED[i] for i in active_class_ids()] == active_classes()
    cfg = tmp_path / "classes.yaml"
    cfg.write_text("active: [water_tank, pool]\n")
    assert active_class_ids(cfg) == [0, 2]                  # ID order, IDs from data/classes.txt
    cfg.write_text("active: [mosquito]\n")
    with pytest.raises(ValueError, match="unknown"):
        active_class_ids(cfg)
