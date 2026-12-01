"""Mapa de ocorrências and report from an inference run (outputs/<raster>/ of aedes.inference).

Privacy (LGPD): the public map and the report never show individual detections. Potential breeding
sites are counted per city block (quadra) when a block layer is given (--blocks, e.g. the municipal
cadastre), otherwise per regular hexagon with sides of `cell_size_m` (or square cells). Units that were imaged
but have no detection are shown with zero, so "nothing found" is distinguishable from "not surveyed".
An internal map with every detection is written only on request (--internal) and is marked as not for
publication.

Outputs (in the run folder): mapa_ocorrencias.html, relatorio.html, ocorrencias_agregadas.geojson and
ocorrencias_agregadas.csv (and mapa_ocorrencias_interno.html with --internal).
The model indicates *potential* breeding sites; no text here claims larvae are present.
"""

import argparse
import hashlib
import html
import json
from datetime import datetime
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from branca.colormap import LinearColormap
from branca.element import Element
from rasterio.enums import Resampling
from rasterio.features import shapes
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union

from aedes.classes import PROJECT_ROOT, active_classes
from aedes.georef import WGS84
from aedes.tiling import valid_mask

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "report.yaml"
PREPROCESS_CONFIG = PROJECT_ROOT / "configs" / "preprocess.yaml"
DISCLAIMER = ("O modelo indica <b>potenciais</b> criadouros do <i>Aedes aegypti</i> visíveis na imagem aérea; "
              "não indica presença de larvas nem substitui a vistoria de campo.")
LIMITATIONS = [
    "O resultado aponta objetos que podem acumular água (potenciais criadouros); não indica presença de larvas "
    "nem de mosquitos.",
    "Só é detectado o que aparece de cima: objetos sob árvores, telhados, toldos ou dentro de imóveis não são vistos.",
    "Objetos pequenos têm detecção mais difícil: a 5 cm por pixel um pneu ocupa cerca de 16 pixels, e o recall "
    "do modelo para pneus, lonas e lixo é bem menor que para piscinas e caixas d'água.",
    "Há falsos positivos, sobretudo objetos claros e redondos em telhados confundidos com caixas d'água.",
    "A imagem retrata o dia do voo; a situação no terreno muda (piscinas tratadas, lixo recolhido).",
    "O modelo foi treinado com ortofotos de poucas cidades; em regiões com padrão construtivo diferente o "
    "desempenho pode cair.",
    "As métricas de validação vêm de um conjunto pequeno; a avaliação final na cidade de teste ainda não foi feita.",
]


# --- Surveyed area and aggregation units ----------------------------------------------------------


def footprint(raster: str | Path, tolerance: int, max_side: int, simplify_m: float, crs,
              min_part_fraction: float = 0.01) -> gpd.GeoSeries:
    """Imaged area of the raster (valid pixels, holes filled), from a reduced read, as one polygon in `crs`."""
    with rasterio.open(raster) as src:
        scale = min(1.0, max_side / max(src.width, src.height))
        h, w = max(1, round(src.height * scale)), max(1, round(src.width * scale))
        data = src.read(out_shape=(src.count, h, w), resampling=Resampling.nearest)
        if data.shape[0] < 3:
            data = np.repeat(data[:1], 3, axis=0)
        transform = src.transform * src.transform.scale(src.width / w, src.height / h)
        mask = valid_mask(data, tolerance)
        polys = [shape(g) for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=transform) if v == 1]
        src_crs = src.crs
    # white roofs and dark shadows look like background: fill the holes and drop small fragments
    parts = [Polygon(p.exterior) for p in polys]
    biggest = max((p.area for p in parts), default=0)
    merged = unary_union([p for p in parts if p.area >= min_part_fraction * biggest])
    geom = gpd.GeoSeries([merged], crs=src_crs).to_crs(crs)
    return geom.buffer(0).simplify(simplify_m)


def square_tiles(bounds, cell_m: float) -> list[Polygon]:
    """Squares of side cell_m aligned to multiples of cell_m, covering bounds (row by row, north first)."""
    x0, y0, x1, y1 = bounds
    xs = np.arange(np.floor(x0 / cell_m) * cell_m, x1, cell_m)
    ys = np.arange(np.floor(y0 / cell_m) * cell_m, y1, cell_m)
    return [box(x, y, x + cell_m, y + cell_m) for y in ys[::-1] for x in xs]


def hexagon_tiles(bounds, side_m: float) -> list[Polygon]:
    """Flat-top regular hexagons with side side_m covering bounds (north first, then west to east).

    Centres sit on a fixed lattice anchored at the CRS origin (x = 1.5 s i, y = sqrt(3) s (j + i/2)), so
    the same place always falls in the same hexagon across runs.
    """
    s, h = side_m, np.sqrt(3) * side_m
    x0, y0, x1, y1 = bounds
    angles = np.radians(np.arange(0, 360, 60))
    ring = np.column_stack([s * np.cos(angles), s * np.sin(angles)])
    hexes = []
    for i in range(int(np.floor((x0 - s) / (1.5 * s))), int(np.ceil((x1 + s) / (1.5 * s))) + 1):
        cx = 1.5 * s * i
        off = 0.5 * h * (i % 2)
        for j in range(int(np.floor((y0 - h - off) / h)), int(np.ceil((y1 + h - off) / h)) + 1):
            hexes.append((-(j * h + off), cx, Polygon(ring + [cx, j * h + off])))
    return [p for *_, p in sorted(hexes, key=lambda t: (t[0], t[1]))]


CELL_SHAPES = {"hexagon": (hexagon_tiles, "H", lambda s: 1.5 * np.sqrt(3) * s ** 2),
               "square": (square_tiles, "C", lambda s: s ** 2)}


def grid_cells(area, cell_m: float, shape_name: str = "hexagon") -> gpd.GeoDataFrame:
    """Regular cells (hexagons of side cell_m, or squares) clipped to `area` (projected CRS, metres)."""
    make, prefix, full_area = CELL_SHAPES[shape_name]
    poly = area.iloc[0]
    cells = gpd.GeoDataFrame(geometry=make(poly.bounds, cell_m), crs=area.crs)
    cells = cells[cells.intersects(poly)].copy()
    cells["geometry"] = cells.intersection(poly)
    # drop slivers of the border (relative to the cell, or to the area when it is smaller than a cell)
    cells = cells[cells.area > 0.01 * min(full_area(cell_m), poly.area)].reset_index(drop=True)
    cells.insert(0, "unit_id", [f"{prefix}{i + 1:04d}" for i in range(len(cells))])
    return cells


def load_blocks(path: str | Path, area, id_field: str | None) -> gpd.GeoDataFrame:
    """City blocks from a vector file, restricted to the surveyed area (geometry clipped to it)."""
    blocks = gpd.read_file(path).to_crs(area.crs)
    poly = area.iloc[0]
    blocks = blocks[blocks.intersects(poly)].copy()
    ids = blocks[id_field].astype(str) if id_field else [f"Q{i + 1:04d}" for i in range(len(blocks))]
    out = gpd.GeoDataFrame({"unit_id": list(ids)}, geometry=blocks.intersection(poly).values, crs=area.crs)
    return out[out.area > 0].reset_index(drop=True)


def aggregate(detections: gpd.GeoDataFrame, units: gpd.GeoDataFrame, classes: list[str],
              max_distance_m: float = 20.0) -> gpd.GeoDataFrame:
    """Count detections per unit (by box centre) and per class; density per hectare of surveyed area."""
    pts = gpd.GeoDataFrame(detections[["class_name"]].copy(),
                           geometry=gpd.points_from_xy(detections["lon"], detections["lat"]), crs=WGS84)
    pts = pts.to_crs(units.crs)
    joined = gpd.sjoin(pts, units[["unit_id", "geometry"]], predicate="within", how="inner")
    rest = pts.loc[~pts.index.isin(joined.index)]
    if len(rest):  # centres just outside the (reduced-resolution) surveyed outline: nearest unit
        near = gpd.sjoin_nearest(rest, units[["unit_id", "geometry"]], how="inner", max_distance=max_distance_m)
        joined = pd.concat([joined, near[~near.index.duplicated()]])
    counts = pd.crosstab(joined["unit_id"], joined["class_name"]).reindex(columns=classes, fill_value=0)
    out = units.copy()
    out["area_ha"] = (out.area / 1e4).round(3)
    for c in classes:
        out[f"n_{c}"] = out["unit_id"].map(counts[c]).fillna(0).astype(int) if c in counts else 0
    out["n_total"] = out[[f"n_{c}" for c in classes]].sum(axis=1)
    out["per_ha"] = (out["n_total"] / out["area_ha"].where(out["area_ha"] > 0)).round(2).fillna(0)
    return out


# --- Map ------------------------------------------------------------------------------------------


def _base_map(area_wgs84) -> folium.Map:
    x0, y0, x1, y1 = area_wgs84.total_bounds
    m = folium.Map(location=[(y0 + y1) / 2, (x0 + x1) / 2], tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Mapa (OpenStreetMap)").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics", name="Satélite (Esri)").add_to(m)
    m.fit_bounds([[y0, x0], [y1, x1]])
    return m


def _note(m: folium.Map, title: str, body: str) -> None:
    box_html = (f'<div style="position:fixed;bottom:24px;left:12px;z-index:9999;max-width:360px;background:white;'
                f'padding:8px 10px;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.3);font:13px sans-serif">'
                f'<b>{title}</b><br>{body}</div>')
    m.get_root().html.add_child(Element(box_html))


def occurrence_map(units: gpd.GeoDataFrame, area, classes: list[str], labels: dict, unit_name: str,
                   title: str) -> folium.Map:
    """Public mapa de ocorrências: units coloured by number of potential breeding sites; no points."""
    u = units.to_crs(WGS84)
    area_wgs84 = area.to_crs(WGS84)
    m = _base_map(area_wgs84)
    vmax = max(int(u["n_total"].max()) if len(u) else 1, 1)
    cmap = LinearColormap(["#fff3b0", "#f4a259", "#d1495b", "#6a040f"], vmin=0, vmax=vmax,
                          caption=f"Potenciais criadouros por {unit_name}")

    def style(feat):
        n = feat["properties"]["n_total"]
        return {"fillColor": cmap(n) if n > 0 else "#d9d9d9", "color": "#555555", "weight": 0.6,
                "fillOpacity": 0.65 if n > 0 else 0.25}

    fields = ["unit_id", "n_total", "per_ha"] + [f"n_{c}" for c in classes]
    aliases = [unit_name.capitalize() + ":", "Total:", "Por hectare:"] + [labels.get(c, c) + ":" for c in classes]
    cols = fields + ["geometry"]
    folium.GeoJson(u[cols].to_json(), name=f"Ocorrências por {unit_name}", style_function=style,
                   highlight_function=lambda f: {"weight": 2, "color": "#000000"},
                   tooltip=folium.GeoJsonTooltip(fields=fields, aliases=aliases, localize=True)).add_to(m)
    folium.GeoJson(area_wgs84.__geo_interface__, name="Área mapeada",
                   style_function=lambda f: {"fill": False, "color": "#1f4e79", "weight": 2, "dashArray": "6 4"}
                   ).add_to(m)
    cmap.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    _note(m, title, DISCLAIMER + f" Contagens agregadas por {unit_name}; imóveis individuais não são exibidos.")
    return m


def internal_map(detections: gpd.GeoDataFrame, area, classes: list[str], labels: dict) -> folium.Map:
    """Every detection as a point (for the health team only; not for publication)."""
    colors = ["#1f77b4", "#d62728", "#e6b800", "#9467bd", "#ff7f0e"]
    m = _base_map(area.to_crs(WGS84))
    for k, c in enumerate(classes):
        layer = folium.FeatureGroup(name=labels.get(c, c))
        for row in detections[detections["class_name"] == c].itertuples():
            folium.CircleMarker([row.lat, row.lon], radius=5, color=colors[k % len(colors)], fill=True,
                                fill_opacity=0.8, weight=1,
                                popup=f"{labels.get(c, c)} — confiança {row.confidence:.2f}").add_to(layer)
        layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    _note(m, "USO INTERNO — NÃO PUBLICAR (LGPD)", DISCLAIMER)
    return m


# --- Report ---------------------------------------------------------------------------------------


def class_summary(detections: pd.DataFrame, classes: list[str], labels: dict, area_km2: float) -> pd.DataFrame:
    """Count, share, density per km² and median box area per class."""
    rows = []
    total = len(detections)
    for c in classes:
        d = detections[detections["class_name"] == c]
        rows.append({"classe": labels.get(c, c), "ocorrências": len(d),
                     "percentual": round(100 * len(d) / total, 1) if total else 0.0,
                     "por km²": round(len(d) / area_km2, 1) if area_km2 else 0.0,
                     "área mediana (m²)": round(float(d["area_m2"].median()), 1) if len(d) else None})
    rows.append({"classe": "total", "ocorrências": total, "percentual": 100.0 if total else 0.0,
                 "por km²": round(total / area_km2, 1) if area_km2 else 0.0, "área mediana (m²)": None})
    return pd.DataFrame(rows)


def br(v, decimals: int | None = None) -> str:
    """Number in Brazilian format (decimal comma, dot for thousands)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    text = f"{v:,.{decimals}f}" if decimals is not None else f"{v:,g}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def _when(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d/%m/%Y %H:%M")
    except (TypeError, ValueError):
        return "—"


METRIC_COLUMNS = ["precision", "recall", "f1", "map50", "map50_95"]


def model_metrics(table: pd.DataFrame, classes: list[str], set_labels: dict) -> pd.DataFrame | None:
    """Per evaluation set: rows of the active classes and their mean ('all'); inactive classes are left out."""
    parts = []
    for key, group in table.groupby("set", sort=False):
        group = group[group["class"].isin(classes)]
        if group.empty:
            continue
        name = set_labels.get(key, key)
        mean = {"set": name, "class": "all", "instances": int(group["instances"].sum()),
                **group[METRIC_COLUMNS].mean().to_dict()}
        parts += [group.assign(set=name), pd.DataFrame([mean])]
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)[["set", "class", "instances"] + METRIC_COLUMNS]


def file_sha1(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, classes="t", na_rep="—", float_format=lambda v: br(v))


def report_html(run: dict, summary: pd.DataFrame, units: gpd.GeoDataFrame, area_km2: float, unit_name: str,
                classes: list[str], labels: dict, metrics: pd.DataFrame | None, unit_note: str = "",
                top_n: int = 10, metrics_note: str = "") -> str:
    cfg = run.get("config", {})
    stats = run.get("stats", {})
    src = Path(run.get("source_raster", ""))
    with_det = units[units["n_total"] > 0]
    top = with_det.sort_values(["n_total", "per_ha"], ascending=False).head(top_n)
    top_tab = top[["unit_id", "n_total", "per_ha"] + [f"n_{c}" for c in classes]].rename(
        columns={"unit_id": unit_name, "n_total": "total", "per_ha": "por ha",
                 **{f"n_{c}": labels.get(c, c) for c in classes}})
    info = [
        ("Ortomosaico", src.name),
        ("Área mapeada", f"{br(area_km2, 3)} km² ({br(area_km2 * 100, 1)} ha)"),
        ("Processado em", _when(run.get("created_utc"))),
        ("Modelo", Path(str(cfg.get("model", "—"))).name),
        ("Limiar de confiança", br(cfg["conf"]) if "conf" in cfg else "—"),
        ("SAHI", "sim" if cfg.get("sahi") else "não"),
        ("GSD de processamento", f"{cfg.get('gsd_m', 0.05) * 100:.0f} cm/pixel"),
        ("Tempo de processamento", f"{br(stats['seconds'], 1)} s" if "seconds" in stats else "—"),
        (f"Unidades de agregação ({unit_name})", f"{len(units)} na área mapeada, {len(with_det)} com ocorrência"),
    ]
    info_html = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>" for k, v in info)
    metrics_html = ""
    if metrics is not None:
        mt = metrics.rename(columns={"set": "conjunto", "class": "classe", "instances": "objetos",
                                     "precision": "precisão", "recall": "recall", "f1": "F1", "map50": "mAP@50",
                                     "map50_95": "mAP@50-95"})
        mt["classe"] = mt["classe"].map(lambda c: labels.get(c, "média" if c == "all" else c))
        for col in ["precisão", "recall", "F1", "mAP@50", "mAP@50-95"]:
            mt[col] = mt[col].map(lambda v: br(v, 2))   # fixed 2 decimals: 0,80, not 0,8
        note = f'<p class="note">{html.escape(metrics_note)}</p>' if metrics_note else ""
        metrics_html = ("<h2>Desempenho do modelo</h2><p>Métricas em imagens que o modelo não viu no treino, só nas "
                        "classes deste relatório: blocos espaciais das cidades de treino sem nenhum tile de treino e "
                        "a cidade de teste, avaliada uma única vez. O recall indica a fração dos objetos anotados "
                        "que o modelo encontra.</p>" + note + _table(mt))
    lim = "".join(f"<li>{html.escape(t)}</li>" for t in LIMITATIONS)
    return f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Relatório de potenciais criadouros — {html.escape(src.stem)}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#222}}
h1{{font-size:1.5em}} h2{{font-size:1.15em;margin-top:1.8em;border-bottom:1px solid #ddd}}
table.t,table.i{{border-collapse:collapse;margin:8px 0}} .t th,.t td,.i th,.i td{{padding:4px 10px;
border-bottom:1px solid #eee;text-align:left}} .t td{{text-align:right}} .t td:first-child{{text-align:left}}
.note{{background:#fff7e0;border-left:4px solid #e0a800;padding:8px 12px}}</style></head><body>
<h1>Relatório de potenciais criadouros do <i>Aedes aegypti</i></h1>
<p class="note">{DISCLAIMER}</p>
<h2>Dados da execução</h2><table class="i">{info_html}</table>
<h2>Ocorrências por classe</h2>{_table(summary)}
<h2>Agregação por {unit_name}</h2>
<p>As ocorrências são contadas por {html.escape(unit_note)}; imóveis individuais não são identificados.
O <a href="mapa_ocorrencias.html">mapa de ocorrências</a> mostra todas as unidades da área mapeada,
inclusive as sem ocorrência.</p>
<p>{unit_name.capitalize()}s com mais potenciais criadouros:</p>{_table(top_tab) if len(top_tab) else "<p>Nenhuma unidade com ocorrência.</p>"}
{metrics_html}
<h2>Limitações do método</h2><ul>{lim}</ul>
<p style="color:#777;font-size:.85em">Gerado em {datetime.now():%d/%m/%Y %H:%M} por aedes-breeding-detection.</p>
</body></html>"""


# --- CLI ------------------------------------------------------------------------------------------


def build(run_dir: Path, cfg: dict, blocks: str | None, internal: bool) -> dict[str, Path]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    classes = active_classes()  # configs/classes.yaml
    labels = cfg["class_labels"]
    tolerance = yaml.safe_load(PREPROCESS_CONFIG.read_text(encoding="utf-8"))["background_tolerance"]
    work_crs = run["working_grid"]["crs"]
    det = gpd.read_file(run_dir / "detections.geojson") if (run_dir / "detections.geojson").stat().st_size else None
    if det is None or det.empty:
        det = gpd.GeoDataFrame({"class_name": [], "lat": [], "lon": [], "confidence": [], "area_m2": []},
                               geometry=[], crs=WGS84)
    det = det[det["class_name"].isin(classes)]  # runs made before a class was deactivated
    area = footprint(run["source_raster"], tolerance, cfg["footprint_max_side"], cfg["footprint_simplify_m"], work_crs)
    if blocks:
        units, unit_name = load_blocks(blocks, area, cfg.get("block_id_field")), "quadra"
        unit_note = "quadras da camada informada"
    else:
        shape_name, side = cfg.get("cell_shape", "hexagon"), cfg["cell_size_m"]
        units = grid_cells(area, side, shape_name)
        if shape_name == "hexagon":
            unit_name = "hexágono"
            unit_note = (f"hexágonos regulares de {br(side)} m de lado "
                         f"({br(CELL_SHAPES['hexagon'][2](side) / 1e4, 1)} ha cada, sem camada de quadras)")
        else:
            unit_name = "célula"
            unit_note = f"células quadradas de {br(side)} m de lado (sem camada de quadras)"
    units = aggregate(det, units, classes)
    area_km2 = float(area.area.iloc[0]) / 1e6

    paths = {"map": run_dir / "mapa_ocorrencias.html", "report": run_dir / "relatorio.html",
             "geojson": run_dir / "ocorrencias_agregadas.geojson", "csv": run_dir / "ocorrencias_agregadas.csv"}
    title = f"Mapa de ocorrências — {Path(run['source_raster']).stem}"
    occurrence_map(units, area, classes, labels, unit_name, title).save(str(paths["map"]))
    units.to_crs(WGS84).to_file(paths["geojson"], driver="GeoJSON")
    pd.DataFrame(units.drop(columns="geometry")).to_csv(paths["csv"], index=False)
    metrics, metrics_note = None, ""
    if cfg.get("model_metrics_csv") and (PROJECT_ROOT / cfg["model_metrics_csv"]).exists():
        table = pd.read_csv(PROJECT_ROOT / cfg["model_metrics_csv"], comment="#")
        metrics = model_metrics(table, classes, cfg.get("model_metrics_sets") or {})
        model = Path(str(run.get("config", {}).get("model", "")))
        used = file_sha1(model if model.is_absolute() else PROJECT_ROOT / model)
        if metrics is not None and "weights_sha1" in table and used not in set(table["weights_sha1"]):
            metrics_note = ("Estas métricas são do modelo de referência (weights/best.pt), não do modelo usado "
                            "nesta execução.")
    summary = class_summary(det, classes, labels, area_km2)
    paths["report"].write_text(report_html(run, summary, units, area_km2, unit_name, classes, labels, metrics,
                                           unit_note, metrics_note=metrics_note),
                               encoding="utf-8")
    if internal:
        paths["internal_map"] = run_dir / "mapa_ocorrencias_interno.html"
        internal_map(det, area, classes, labels).save(str(paths["internal_map"]))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run folder of aedes.inference (outputs/<raster>)")
    parser.add_argument("--blocks", help="vector file with city blocks (quadras); default: regular grid cells")
    parser.add_argument("--cell-size", type=float, help="overrides cell_size_m")
    parser.add_argument("--cell-shape", choices=sorted(CELL_SHAPES), help="overrides cell_shape")
    parser.add_argument("--internal", action="store_true",
                        help="also write a map with every detection (internal use only, not for publication)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.cell_size:
        cfg["cell_size_m"] = args.cell_size
    if args.cell_shape:
        cfg["cell_shape"] = args.cell_shape
    paths = build(Path(args.run), cfg, args.blocks, args.internal)
    print("\n".join(f"{k}: {v}" for k, v in paths.items()))


if __name__ == "__main__":
    main()
