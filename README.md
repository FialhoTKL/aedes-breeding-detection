# aedes-breeding-detection

[![testes](https://github.com/FialhoTKL/aedes-breeding-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/FialhoTKL/aedes-breeding-detection/actions/workflows/tests.yml)

Detecção de **potenciais** criadouros do *Aedes aegypti* em ortomosaicos de drone com YOLO.
Projeto final do Future Tech Leaders Brasil — Space Tech Bootcamp 2026.
Autor: Rafael de Campos Fialho.

O algoritmo recebe um ortomosaico GeoTIFF e devolve as detecções georreferenciadas (GeoJSON em
WGS84 e CSV), um relatório e um **mapa de ocorrências**. O modelo indica potenciais criadouros; ele
não afirma a presença de larvas.

## Resultados

Modelo publicado: YOLO26s treinado só com **piscina** e **caixa d'água ou tambor aberto** (as classes
ativas, em `configs/classes.yaml`), em tiles de 1024 px a 5 cm/pixel.

| Conjunto | Tiles | Objetos | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| Fora do treino (blocos espaciais das cidades de treino) | 423 | 284 | 0,82 | 0,84 | 0,65 |
| Teste em Indiana (SP), cidade nunca usada no treino, avaliada uma vez | 300 | 115 | 0,75 | 0,80 | 0,55 |

Por classe em Indiana: piscina 0,79 e caixa d'água 0,82 de mAP@50. Velocidade: ~24 s/km² numa RTX 4060 Ti
(FP16) e ~150 s/km² em CPU com 2 threads. Métricas completas em `configs/model_metrics.csv`.

Página do projeto, com o mapa de ocorrências de exemplo: <https://fialhotkl.github.io/aedes-breeding-detection/>.

No Hugging Face: [modelo](https://huggingface.co/FialhoTKL/aedes-breeding-yolo26s) (pesos e model card) e [dataset](https://huggingface.co/datasets/FialhoTKL/aedes-breeding-tiles) (1.175 tiles rotulados, CC BY-NC 4.0). A demo roda localmente: `python app/app.py`.

## Classes

| ID | Classe | Descrição | No modelo publicado |
|---|---|---|---|
| 0 | `pool` | piscina | ativa |
| 1 | `tire` | pneu | inativa (poucos exemplos) |
| 2 | `water_tank` | caixa d'água ou tambor aberto | ativa |
| 3 | `tarp` | lona | inativa |
| 4 | `trash` | lixo e recipientes descartados | inativa |

As classes inativas continuam nos rótulos com os mesmos IDs; reativar é editar `configs/classes.yaml`.

## Instalação

Requer Python 3.11 e, para treino e inferência rápida, GPU NVIDIA com CUDA.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest                           # pytest -m "not gpu" sem CUDA
```

`requirements.txt` aponta o índice do PyTorch com CUDA 12.8. Para CPU, troque a linha
`--extra-index-url` por `https://download.pytorch.org/whl/cpu`. Os pesos (`weights/best.pt`) não são
versionados: baixe o `best.pt` do repositório do modelo no Hugging Face e coloque em `weights/`.

## Uso

```bash
# detecções georreferenciadas de um ortomosaico (qualquer GSD e CRS; reamostra para 5 cm em memória)
python -m aedes.inference --input ortho.tif --out outputs/          # --device cpu sem GPU; --sahi opcional
# mapa de ocorrências (agregado em hexágonos de 100 m ou por quadra) e relatório em português
python -m aedes.report --run outputs/ortho                         # --blocks quadras.gpkg para usar quadras
# demo local (Gradio): envie um recorte GeoTIFF e veja o mapa de ocorrências
python app/app.py
```

Saídas em `outputs/<raster>/`: `detections.geojson` e `detections.csv` (classe, confiança, caixa em pixels,
lat/lon em WGS84, área em m²), `mapa_ocorrencias.html`, `relatorio.html` e `ocorrencias_agregadas.*`.

## Reprodução

Os ortomosaicos, os tiles e os pesos não estão no repositório; o dataset de tiles rotulados está no
Hugging Face (sem a cidade de teste). Com os ortomosaicos em `data/raw/`:

```bash
python -m aedes.resample --input data/raw --out data/resampled      # GSD de 5 cm (GDAL do QGIS para ECW)
python -m aedes.tiling --input data/resampled --out data/tiles      # tiles de 1024 px e index.csv
python -m aedes.quality                                             # triagem de borrão e derretimento
python -m aedes.annotations check                                   # valida os rótulos
python -m aedes.splits                                              # treino e validação por blocos
python -m aedes.train --model weights/yolo26s.pt --name main_s      # 150 épocas, classes ativas
python -m aedes.evaluate model --weights runs/train/main_s/weights/best.pt --train-list runs/train/main_s/splits/train.txt --name main_s
python -m aedes.publish build --user <usuario_hf>                   # pacotes do Hugging Face em outputs/hf/
```

Todos os parâmetros ficam em `configs/`. O teste na cidade de teste é feito uma única vez por versão de
modelo (`--split test --final-test`).

## Fluxo de trabalho

1. Reamostragem de cada ortomosaico para GSD de 5 cm/px (`aedes.resample`).
2. Geração de tiles de 1024×1024 px com 20% de sobreposição e índice georreferenciado (`aedes.tiling`).
3. Anotação no LabelImg (formato YOLO), com pré-anotação pelo modelo (`aedes.annotations prelabel`).
4. Treino YOLO com divisão por cidade (Indiana reservada para teste) e validação por blocos espaciais.
5. Inferência em janelas, em lotes na GPU, com fusão das detecções entre janelas (`aedes.inference`).
6. Exportação para GeoJSON/CSV, relatório e mapa de ocorrências (`aedes.export`, `aedes.report`).

## Estrutura

```
configs/      parâmetros (pré-processamento, treino, inferência, relatório, demo, publicação)
data/         classes.txt, metadata.csv e splits/ (versionados); raw/, resampled/ e tiles/ não versionados
src/aedes/    código do pacote
tests/        testes (pytest)
app/          demo Gradio (local)
site/         página do GitHub Pages (mapa e relatório de exemplo)
.github/      integração contínua (testes) e publicação da página
outputs/      resultados de execução (não versionado)
```

## Dados e licenças

Os ortomosaicos, tiles e pesos não são versionados. A origem e a licença de cada ortofoto e de cada
dataset público ficam registradas em `data/metadata.csv` e nesta seção.

| Dataset | Origem | Licença |
|---|---|---|
| Caixas e Piscinas v1 (Aero) | [Roboflow Universe](https://universe.roboflow.com/aero-txf1a/caixas-e-piscinas/dataset/1) — 811 imagens de drone distintas; usadas só no treino, com os rótulos de piscina e caixas d'água pseudo-rotuladas | CC BY 4.0 |

Os rótulos "Caixa" desse dataset seguem outro critério (marcam só parte das caixas d'água) e não são usados. As imagens foram reescaladas para ~5 cm/pixel pela mediana do tamanho das caixas d'água.

Ortofotos em uso cuja origem foi confirmada no [OpenAerialMap](https://openaerialmap.org) (mesma área e
mesmo GSD; link de cada registro em `data/metadata.csv`):

| Ortofoto | Autoria | Data do voo | Licença |
|---|---|---|---|
| Córrego Lava-Pés (Silvânia, GO) | Lapig/UFG | 30/06/2015 | CC BY 4.0 |
| Jardim Leonor | Iron Drones | 02/01/2026 | CC BY-NC 4.0 (uso não comercial) |
| Londrina JK (PR) | André Ayres Martinez | 15/01/2023 | CC BY 4.0 |
| Morada Nova | Paulo Rafael Alves | 29/01/2022 | CC BY 4.0 |
| Rio Claro (SP) | 99GEO Tecnologia | 20/06/2019 | CC BY 4.0 |
| Suryabinayak (Nepal) | Gokul Bhandari / Geo Service Nepal | — | CC BY 4.0 |

Barreiras (7 áreas), Álvares Machado (2) e Presidente Prudente (2) são de produção própria do autor, sem
restrições de uso. Indiana, a cidade de teste, é um mosaico acadêmico usado só para avaliação: nem a
ortofoto nem os tiles dela são disponibilizados, só as métricas do teste.

Como Jardim Leonor é CC BY-NC 4.0, o dataset publicado sai sob **CC BY-NC 4.0**, com a atribuição de cada
ortofoto acima, e o model card avisa que os pesos foram treinados com uma parte de dados não comerciais.

Os tiles publicados têm 5 cm/pixel, resolução em que rostos e placas de veículos não são legíveis; as
ortofotos originais não são publicadas. No mapa público, as ocorrências são agregadas por quadra ou
hexágono, sem expor imóveis individuais.

## Licença

Código sob AGPL-3.0, compatível com o Ultralytics YOLO (veja `LICENSE`). Pesos sob AGPL-3.0; parte dos dados de treino é CC BY-NC 4.0 (Jardim Leonor). Dataset de tiles sob CC BY-NC 4.0.
