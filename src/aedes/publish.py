"""Hugging Face packages: model (weights + model card), dataset (tiles + labels + card) and Space (demo).

    python -m aedes.publish build --user <hf_user>            # builds outputs/hf/{model,dataset,space}
    python -m aedes.publish upload --user <hf_user> --what model dataset   # space needs Hugging Face PRO

`build` only writes local folders. `upload` creates the repositories and sends the folders; it needs
`hf auth login` done by the user beforehand. Indiana (test city) is never published.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

import pandas as pd
import yaml

from aedes.classes import PROJECT_ROOT, active_classes, load_classes

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "publish.yaml"
TILES_DIR = PROJECT_ROOT / "data" / "tiles"
SPLIT_NAMES = {"heldout": "fora do treino (blocos sem nenhum tile de treino)", "test": "teste em Indiana (SP)"}


def repo_ids(cfg: dict, user: str) -> dict[str, str]:
    return {k: f"{user}/{cfg[f'{k}_repo']}" for k in ("model", "dataset", "space")}


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)          # same drive: no extra space
    except OSError:
        shutil.copy2(src, dst)


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- Metrics and attribution ----------------------------------------------------------------------


def active_metrics(path: Path = PROJECT_ROOT / "configs" / "model_metrics.csv") -> pd.DataFrame:
    """Per set: active classes and their mean, as in the report."""
    from aedes.report import model_metrics

    table = pd.read_csv(path, comment="#")
    return model_metrics(table, active_classes(), SPLIT_NAMES)


def attribution(metadata: pd.DataFrame) -> pd.DataFrame:
    """One row per orthophoto in the published dataset (dev cities, no excluded/test/public rows)."""
    keep = metadata["split"].fillna("").eq("")
    cols = ["raster_file", "city", "site", "flight_date", "gsd_original_cm", "sensor", "source", "license"]
    return metadata.loc[keep, cols].reset_index(drop=True)


def metrics_markdown(m: pd.DataFrame, labels: dict) -> str:
    rows = ["| Conjunto | Classe | Objetos | Precisão | Recall | F1 | mAP@50 | mAP@50-95 |", "|---|---|---|---|---|---|---|---|"]
    for r in m.itertuples():
        name = "**média**" if r[2] == "all" else labels.get(r[2], r[2])
        vals = " | ".join(f"{v:.2f}".replace(".", ",") for v in (r.precision, r.recall, r.f1, r.map50, r.map50_95))
        rows.append(f"| {r.set} | {name} | {r.instances} | {vals} |")
    return "\n".join(rows)


def attribution_markdown(att: pd.DataFrame) -> str:
    rows = ["| Ortofoto | Cidade | Origem | Licença |", "|---|---|---|---|"]
    for r in att.itertuples():
        rows.append(f"| {r.raster_file} | {r.city} | {r.source} | {r.license} |")
    return "\n".join(rows)


# --- Cards ----------------------------------------------------------------------------------------


def model_card(cfg: dict, ids: dict, metrics: pd.DataFrame, labels: dict, weights_sha1: str) -> str:
    names = load_classes()
    active = active_classes()
    ids_active = [names.index(c) for c in active]
    return f"""---
license: {cfg['model_license']}
library_name: ultralytics
pipeline_tag: object-detection
tags: [yolo, yolo26, object-detection, aedes-aegypti, dengue, drone, orthomosaic, public-health]
datasets: [{ids['dataset']}]
---

# Potenciais criadouros do *Aedes aegypti* em ortomosaicos de drone (YOLO26s)

Detector de **piscinas** e **caixas d'água ou tambores abertos** em ortomosaicos de drone a **5 cm/pixel**,
treinado em tiles de 1024×1024 px de cidades brasileiras e do Nepal. Projeto final do Future Tech Leaders
Brasil (Space Tech Bootcamp 2026), de Rafael de Campos Fialho.

> O modelo indica **potenciais** criadouros visíveis na imagem aérea. Não indica presença de larvas nem
> substitui a vistoria em campo.

Código, pipeline completo e demo local (`python app/app.py`): {cfg.get('github_repo') or 'repositório do projeto'} ·
Dataset: [{ids['dataset']}](https://huggingface.co/datasets/{ids['dataset']})

## Uso

O modelo tem {len(names)} saídas de classe ({', '.join(f'{i} {n}' for i, n in enumerate(names))}), mas foi
treinado só com {' e '.join(active)}; as outras viraram fundo. Use sempre `classes={ids_active}` e imagens a
5 cm/pixel em janelas de 1024 px:

```python
from ultralytics import YOLO
model = YOLO("best.pt")
results = model.predict("tile_1024px_5cm.png", imgsz=1024, conf=0.3, classes={ids_active})
```

Para um ortomosaico GeoTIFF inteiro (reamostragem, janelas com sobreposição, fusão entre janelas,
coordenadas em WGS84 e mapa de ocorrências), use o pipeline do código do projeto:
`python -m aedes.inference --input ortho.tif --out outputs/` e `python -m aedes.report --run outputs/<raster>`.

## Avaliação

Métricas só nas classes ativas, em imagens que o modelo não viu no treino: blocos espaciais de 4096 px
das cidades de treino sem nenhum tile de treino, e a cidade de teste (Indiana, SP), avaliada uma única vez
(30/11/2026). Indiana não está no dataset publicado.

{metrics_markdown(metrics, labels)}

- Desempenho por GSD original: as ortofotos de treino têm de 2 a 5,4 cm; nenhuma de 7–10 cm.
- Velocidade (RTX 4060 Ti, FP16): ~24 s/km² sem SAHI; CPU com 2 threads: ~151 s/km².
- Os tamanhos n, s e m empataram; o s foi escolhido pelo equilíbrio entre as classes.

## Treino

YOLO26s (Ultralytics 8.4.184), 150 épocas, imagens de 1024 px, `classes={ids_active}`. Treino com 420 tiles
(183 piscinas, 681 caixas d'água, 84 negativos) e validação com 235 tiles, divididos por blocos espaciais.
SHA-1 dos pesos: `{weights_sha1}`.

## Limitações

- Só objetos visíveis de cima: caixas sob telhado e recipientes pequenos (pneus, lixo) não são detectados.
- Caixas d'água são detectadas com ou sem tampa: a 5 cm/pixel nem sempre dá para ver a tampa, então uma
  detecção não quer dizer que a caixa esteja aberta.
- Desempenho medido em poucas cidades; outras regiões, épocas e câmeras podem ter resultado diferente.
- Imagens com GSD muito diferente de 5 cm precisam ser reamostradas (o pipeline faz isso).

## Licença

Pesos sob {cfg['model_license'].upper()} (derivados do Ultralytics YOLO). Parte dos dados de treino
(Jardim Leonor) é CC BY-NC 4.0: para uso comercial, retreine sem essa ortofoto. Atribuição das ortofotos no
card do dataset.
"""


def dataset_card(cfg: dict, ids: dict, tiles: pd.DataFrame, att: pd.DataFrame, labels: dict) -> str:
    names = load_classes()
    counts = tiles.groupby("split").size().to_dict()
    return f"""---
license: {cfg['dataset_license']}
task_categories: [object-detection]
tags: [aedes-aegypti, dengue, drone, orthomosaic, yolo, public-health, remote-sensing]
size_categories: [1K<n<10K]
pretty_name: Potenciais criadouros do Aedes aegypti em ortomosaicos de drone
---

# Potenciais criadouros do *Aedes aegypti*: tiles de ortomosaicos de drone

{len(tiles)} tiles de 1024×1024 px a **5 cm/pixel**, com rótulos no formato YOLO (caixas normalizadas),
de {tiles['city'].nunique()} cidades. Usado para treinar [{ids['model']}](https://huggingface.co/{ids['model']}).
Projeto final do Future Tech Leaders Brasil (Space Tech Bootcamp 2026), de Rafael de Campos Fialho.

> Os rótulos marcam **potenciais** criadouros visíveis na imagem aérea; não indicam presença de larvas.

## Conteúdo

- `images/<cidade>-<área>/*.png` e `labels/<cidade>-<área>/*.txt` (tile sem objeto = arquivo vazio).
- `tiles.csv`: tile, cidade, ortofoto de origem, deslocamento em pixels, CRS e transform (georreferência
  do tile), conjunto (`train`, `val` ou `unused`) e licença.
- `splits/train.txt` e `splits/val.txt`: divisão usada no treino (validação por blocos espaciais de
  4096 px; tiles de treino vizinhos da validação ficam em `unused`). Conjuntos: {counts}.
- `data.yaml`: configuração pronta para o Ultralytics.

## Classes

{chr(10).join(f'- `{i}` {n}' for i, n in enumerate(names))}

O modelo publicado usa só `pool` e `water_tank`. As outras classes têm poucos exemplos e foram mantidas
como estão (rótulos opcionais: nem todo pneu, lona ou lixo está marcado).

## Origem e licença

Dataset sob **CC BY-NC 4.0** (uma das ortofotos é não comercial). Atribuição de cada ortofoto:

{attribution_markdown(att)}

Os tiles estão a 5 cm/pixel, resolução em que rostos e placas de veículos não são legíveis; as ortofotos
originais não são publicadas. A cidade de teste (Indiana, SP) não faz parte deste dataset.
"""


def space_readme(cfg: dict, ids: dict) -> str:
    return f"""---
title: Potenciais criadouros do Aedes aegypti
emoji: 🦟
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.30.0
app_file: app.py
python_version: "3.11"
license: {cfg['model_license']}
models: [{ids['model']}]
datasets: [{ids['dataset']}]
---

Demo do detector de potenciais criadouros do *Aedes aegypti* em ortomosaicos de drone. Envie um recorte
GeoTIFF e receba o mapa de ocorrências (agregado em hexágonos de 100 m) e o relatório. Modelo:
[{ids['model']}](https://huggingface.co/{ids['model']}).
"""


# --- Builders -------------------------------------------------------------------------------------


def published_tiles() -> pd.DataFrame:
    """Reviewed, approved tiles of the development cities (never the test city) with split and license."""
    from aedes.annotations import from_rasters
    from aedes.quality import load_excluded
    from aedes.resample import DEFAULT_METADATA, TEST, safe_stem, split_stems

    index = pd.read_csv(TILES_DIR / "index.csv", dtype={"site": str, "flight_date": str})
    reviewed = {p.stem + ".png" for p in (TILES_DIR / "labels").rglob("*.txt")} - load_excluded()
    test = set(index.loc[from_rasters(index, split_stems(DEFAULT_METADATA, TEST)), "tile"])
    tiles = index[index["tile"].isin(reviewed - test)].copy()
    assignment = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "assignment.csv")[["tile", "split"]]
    tiles = tiles.merge(assignment, on="tile", how="left")
    tiles["split"] = tiles["split"].fillna("unused")
    meta = pd.read_csv(DEFAULT_METADATA)
    meta["source_raster"] = meta["raster_file"].map(lambda f: safe_stem(f) + ".tif")
    tiles = tiles.merge(meta[["source_raster", "license"]], on="source_raster", how="left")
    if tiles["split"].eq("test").any() or tiles["license"].isna().any():
        raise ValueError("test tiles or tiles without license would be published")
    return tiles


def build_model(cfg: dict, ids: dict, out: Path, labels: dict) -> Path:
    weights = PROJECT_ROOT / "weights" / "best.pt"
    out.mkdir(parents=True, exist_ok=True)
    link_or_copy(weights, out / "best.pt")
    metrics = active_metrics()
    table = pd.read_csv(PROJECT_ROOT / "configs" / "model_metrics.csv", comment="#")
    digest = sha1(weights)
    if digest not in set(table["weights_sha1"]):
        raise ValueError("weights/best.pt is not the model of configs/model_metrics.csv")
    (out / "README.md").write_text(model_card(cfg, ids, metrics, labels, digest), encoding="utf-8")
    shutil.copy2(PROJECT_ROOT / "configs" / "model_metrics.csv", out / "model_metrics.csv")
    return out


def build_dataset(cfg: dict, ids: dict, out: Path, labels: dict) -> Path:
    tiles = published_tiles()
    for p in tiles["image_path"]:
        rel = Path(p)                                     # images/<city-site>/<tile>.png
        link_or_copy(TILES_DIR / rel, out / rel)
        lab = Path("labels") / rel.parent.name / (rel.stem + ".txt")
        link_or_copy(TILES_DIR / lab, out / lab)
    cols = ["tile", "image_path", "city", "site", "source_raster", "x_off", "y_off", "width", "height", "crs",
            "transform", "split", "license"]
    tiles[cols].to_csv(out / "tiles.csv", index=False)
    (out / "splits").mkdir(exist_ok=True)
    for split in ("train", "val"):
        lines = ["./" + p for p in tiles.loc[tiles["split"] == split, "image_path"]]
        (out / "splits" / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    names = dict(enumerate(load_classes()))
    data = {"path": ".", "train": "splits/train.txt", "val": "splits/val.txt", "names": names}
    (out / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    att = attribution(pd.read_csv(PROJECT_ROOT / "data" / "metadata.csv"))
    (out / "README.md").write_text(dataset_card(cfg, ids, tiles, att, labels), encoding="utf-8")
    return out


def build_space(cfg: dict, ids: dict, out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(PROJECT_ROOT / "src" / "aedes", out / "src" / "aedes",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in (PROJECT_ROOT / "configs").glob("*"):
        if f.suffix in (".yaml", ".csv") and f.name not in ("publish.yaml",):
            link_or_copy(f, out / "configs" / f.name)
    link_or_copy(PROJECT_ROOT / "data" / "classes.txt", out / "data" / "classes.txt")
    link_or_copy(PROJECT_ROOT / "weights" / "best.pt", out / "weights" / "best.pt")
    shutil.copy2(PROJECT_ROOT / "app" / "app.py", out / "app.py")
    examples = PROJECT_ROOT / "app" / "examples"
    for f in examples.glob("*.tif") if examples.is_dir() else []:
        link_or_copy(f, out / "examples" / f.name)
    (out / "requirements.txt").write_text("\n".join(cfg["space_requirements"]) + "\n", encoding="utf-8")
    (out / "packages.txt").write_text("libgl1\nlibglib2.0-0\n", encoding="utf-8")   # OpenCV system libraries
    (out / "README.md").write_text(space_readme(cfg, ids), encoding="utf-8")
    return out


def upload(cfg: dict, ids: dict, out_dir: Path, what: list[str]) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    kinds = {"model": "model", "dataset": "dataset", "space": "space"}
    for name in what:
        extra = {"space_sdk": "gradio"} if name == "space" else {}
        api.create_repo(ids[name], repo_type=kinds[name], private=cfg["private"], exist_ok=True, **extra)
        api.upload_folder(repo_id=ids[name], repo_type=kinds[name], folder_path=out_dir / name,
                          commit_message="Publicação do projeto aedes-breeding-detection")
        print(f"{name}: https://huggingface.co/{'' if name == 'model' else name + 's/'}{ids[name]}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["build", "upload"])
    parser.add_argument("--user", help="Hugging Face user or organisation (overrides hf_user)")
    parser.add_argument("--what", nargs="+", choices=["model", "dataset", "space"], default=["model", "dataset"])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    user = args.user or cfg.get("hf_user")
    if not user:
        raise SystemExit("Set hf_user in configs/publish.yaml or pass --user.")
    ids = repo_ids(cfg, user)
    out_dir = PROJECT_ROOT / cfg["out_dir"]
    labels = yaml.safe_load((PROJECT_ROOT / "configs" / "report.yaml").read_text(encoding="utf-8"))["class_labels"]
    if args.command == "build":
        builders = {"model": lambda: build_model(cfg, ids, out_dir / "model", labels),
                    "dataset": lambda: build_dataset(cfg, ids, out_dir / "dataset", labels),
                    "space": lambda: build_space(cfg, ids, out_dir / "space")}
        for name in args.what:
            print(f"{name}: {builders[name]()}")
    else:
        upload(cfg, ids, out_dir, args.what)


if __name__ == "__main__":
    main()
