import pandas as pd
import yaml

from aedes.classes import PROJECT_ROOT
from aedes.publish import active_metrics, attribution, dataset_card, model_card, repo_ids, space_readme

CFG = yaml.safe_load((PROJECT_ROOT / "configs" / "publish.yaml").read_text(encoding="utf-8"))
IDS = repo_ids(CFG, "usuario")
LABELS = {"pool": "piscina", "water_tank": "caixa d'água ou tambor"}


def test_model_card_has_usage_metrics_and_disclaimer():
    card = model_card(CFG, IDS, active_metrics(), LABELS, "abc123")
    assert card.startswith("---\nlicense: agpl-3.0") and "datasets: [usuario/aedes-breeding-tiles]" in card
    assert "classes=[0, 2]" in card and "potenciais" in card and "presença de larvas" in card
    assert "teste em Indiana" in card and "**média**" in card and "CC BY-NC 4.0" in card
    assert "tire" in card                       # the 5-class head is explained to users


def test_dataset_card_and_attribution_exclude_test_and_public_rows():
    meta = pd.read_csv(PROJECT_ROOT / "data" / "metadata.csv")
    att = attribution(meta)
    assert not att["city"].isin(["indiana", "publico"]).any()
    assert att["license"].notna().all()
    tiles = pd.DataFrame({"city": ["a", "b"], "split": ["train", "val"]})
    card = dataset_card(CFG, IDS, tiles, att, LABELS)
    assert "license: cc-by-nc-4.0" in card and "Indiana" in card and "Jardim_Leonor.tif" in card


def test_space_readme_header():
    readme = space_readme(CFG, IDS)
    assert "sdk: gradio" in readme and "app_file: app.py" in readme and "usuario/aedes-breeding-yolo26s" in readme
