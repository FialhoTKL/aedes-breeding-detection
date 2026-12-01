"""Demo Gradio: envie um recorte de ortomosaico (GeoTIFF) e receba o mapa de ocorrências e o relatório.

Roda localmente (python app/app.py) e no Hugging Face Spaces. Limites em configs/demo.yaml.
"""

import html
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").is_dir() else HERE.parent   # Spaces: app.py at the root; locally: app/app.py
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402
import yaml  # noqa: E402

from aedes import demo  # noqa: E402
from aedes.inference import Predictor  # noqa: E402
from aedes.report import DEFAULT_CONFIG as REPORT_CONFIG, br  # noqa: E402

CFG = demo.load_demo_config()
INF = demo.inference_config(CFG)
REPORT = yaml.safe_load(REPORT_CONFIG.read_text(encoding="utf-8"))
LABELS = REPORT["class_labels"]
PREDICTOR = Predictor(INF)
OUT_ROOT = Path(tempfile.mkdtemp(prefix="aedes_demo_"))

INTRO = f"""
# Potenciais criadouros do *Aedes aegypti* em ortomosaicos de drone

Envie um recorte de ortomosaico **GeoTIFF** (com sistema de coordenadas). O modelo procura **piscinas** e
**caixas d'água ou tambores abertos** e devolve o **mapa de ocorrências**, agregado em hexágonos de 100 m,
e um relatório.

Limites desta demo (CPU, sem GPU): até **{br(CFG['max_area_km2'])} km²** de extensão e **{CFG['max_file_mb']} MB**
por arquivo; uma análise de cada vez, em geral de 1 a 2 minutos.

> O modelo indica **potenciais** criadouros visíveis na imagem aérea; não indica presença de larvas nem
> substitui a vistoria em campo.
"""


def analyze(file):
    if file is None:
        raise gr.Error("Escolha um arquivo GeoTIFF.")
    try:
        res = demo.run_demo(file, OUT_ROOT, CFG, INF, REPORT, PREDICTOR)
    except demo.UploadError as e:
        raise gr.Error(str(e))
    counts = res["counts"]
    total = sum(counts.values())
    lines = [f"**{total} ocorrências** em {br(res['area_km2'], 3)} km² de extensão "
             f"({br(res['stats']['seconds'], 0)} s de processamento)."]
    lines += [f"- {LABELS.get(c, c)}: {n}" for c, n in sorted(counts.items(), key=lambda kv: -kv[1])]
    map_html = ""
    if "map" in res:
        doc = Path(res["map"]).read_text(encoding="utf-8")
        map_html = (f'<iframe srcdoc="{html.escape(doc)}" style="width:100%;height:560px;border:0" '
                    'title="Mapa de ocorrências"></iframe>')
    files = [str(res[k]) for k in ("report", "map", "geojson", "csv") if k in res]
    return "\n".join(lines), map_html, files


with gr.Blocks(title="Potenciais criadouros do Aedes aegypti") as app:
    gr.Markdown(INTRO)
    with gr.Row():
        upload = gr.File(label="Ortomosaico GeoTIFF", file_types=CFG["accepted_formats"], type="filepath")
        summary = gr.Markdown()
    button = gr.Button("Analisar", variant="primary")
    occurrence_map = gr.HTML(label="Mapa de ocorrências")
    downloads = gr.File(label="Relatório, mapa e detecções", file_count="multiple")
    example = HERE / "examples" / CFG["example"] if CFG.get("example") else None
    if example is not None and example.exists():
        gr.Examples([[str(example)]], inputs=upload, label="Exemplo (Presidente Prudente, produção própria)")
    button.click(analyze, inputs=upload, outputs=[summary, occurrence_map, downloads])

app.queue(default_concurrency_limit=CFG.get("concurrency", 1))

if __name__ == "__main__":
    app.launch(max_file_size=f"{CFG['max_file_mb']}mb")
