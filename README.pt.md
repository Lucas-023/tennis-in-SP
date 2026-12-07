# Quantas quadras de tênis descobertas existem em São Paulo?

[English](README.md) | **Português**

**Resposta: cerca de 1.490 quadras de tênis descobertas (IC 95 % 1.320–1.706)** no
município de São Paulo, segundo as ortofotos aéreas de 2017 da Prefeitura.
Faixa conservadora: **1.124–1.724** (antes de reexaminar as discordâncias da
auditoria; ver [relatório §6](docs/pt/report.md#6-estimativa)).

| Definição de "quadra de tênis" | Estimativa | IC 95 % |
|---|---|---|
| **Principal:** só tênis + poliesportivas com linhas de tênis + incertas | **1.486** | 1.320–1.706 |
| Sem as incertas | 1.432 | 1.297–1.616 |
| Estrita: só quadras exclusivas de tênis | 1.217 | 1.038–1.352 |

Uma contagem exata não é observável em imagens (quadras cobertas, árvores,
sombras, poliesportivas ambíguas). Por isso a resposta é uma **estimativa
estatística com intervalo de confiança**. Um detector de caixas orientadas,
ajustado para São Paulo, conta as quadras em todos os tiles urbanos da cidade.
Uma amostra aleatória de tiles, auditada à mão, corrige as quadras que o
detector perde e as que ele inventa.

**Teste com um comando** (sem GPU, sem download, ~15 s): `python3 scripts/demo.py`
(ver o [guia de demonstração](#guia-de-demonstração)).

- Relatório completo, decisões, resultados e limitações: [`docs/pt/report.md`](docs/pt/report.md)
- Pipeline técnico, etapa por etapa: [`docs/pt/pipeline.md`](docs/pt/pipeline.md)
- O que conta como quadra: [`docs/pt/annotation_guidelines.md`](docs/pt/annotation_guidelines.md)
- Mapa interativo das 1.348 detecções contadas: [`docs/courts_map.html`](docs/courts_map.html) (abrir no navegador)

![mapa](docs/img/courts_map.png)

---

## Visão geral

1. **Grade.** O município (limite do IBGE, 1.521 km²) é dividido em 22.182 tiles
   de 1024 × 1024 px a 0,3 m/px (307 m). Os tiles se sobrepõem em 40 m, e cada
   um tem um *núcleo* sem sobreposição, para nenhuma quadra ser contada duas
   vezes.
2. **Estratos.** Todos os tiles urbanos (16.147) são processados. Os rurais são
   sorteados: 20 % dos que têm edificações e 10 % dos vazios (mata, represas).
3. **Imagens.** Ortofotos do GeoSampa (Prefeitura de São Paulo), levantamento de
   2017, baixadas pelo WMS público (16.833 tiles).
4. **Rótulos.** 760 tiles rotulados à mão com uma ferramenta feita para isso:
   - um conjunto de **auditoria** sorteado (360 tiles, nunca usado em treino ou
     ajuste);
   - um conjunto **dev** (100) e um de **treino** (300).

   As quadras duvidosas foram decididas na ortofoto de 2020 a 10 cm.
5. **Detector.** YOLO11m-OBB pré-treinado no DOTA (que tem a classe *tennis
   court*), ajustado no conjunto de treino. F1 no dev: 0,76 → **0,92**.
6. **Contagem.** O modelo roda em todos os tiles: 1.348 detecções no limiar
   escolhido no dev.
7. **Estimativa.** *Estimador por diferença* em cada estrato: contagem do
   modelo + erro médio por tile medido na auditoria, com IC por bootstrap
   estratificado.
8. **Checagens.** 200 detecções sorteadas, revistas à mão: 199 quadras + 1
   incerta, 0 falsos positivos (precisão ≥ 0,98). Então há pelo menos ~1.320
   quadras reais entre as detecções, sem supor nenhum recall.

## Arquitetura

```mermaid
flowchart LR
    subgraph Laptop [notebook: tem internet]
      A[geo_common.py<br/>limite, grade] --> B[build_tile_plan.py<br/>estratos, amostras]
      B --> C[download_orthophotos.py<br/>WMS GeoSampa]
      C --> D[make_annotation_sets.py<br/>auditoria / dev / treino]
      D --> E[annotate.py<br/>ferramenta de anotação]
    end
    subgraph VM [VM: V100, sem internet]
      F[train_obb.py<br/>ajuste fino YOLO-OBB] --> G[predict_obb.py<br/>todos os tiles → CSV georreferenciado]
    end
    E --> F
    G --> H[evaluate_detections.py<br/>P/R/F1, recortes de erros]
    G --> I[estimate_count.py<br/>estimador por diferença + bootstrap]
    G --> J[check_detections.py<br/>checagem de precisão]
    I --> K[make_map.py<br/>mapas]
    L[demo.py<br/>demo em um comando] -.-> I & J & K
```

Um script por etapa: cada um lê os arquivos da etapa anterior, grava suas
saídas e um log, e pode ser rodado de novo ou retomado sozinho.

| Script | O que faz |
|---|---|
| `scripts/demo.py` | **demo em um comando**: estimativa, checagem de precisão e mapas a partir dos arquivos do repositório; `--detect` também roda o checkpoint nos tiles do dev |
| `scripts/geo_common.py` | projeção (EPSG:31983), limite do IBGE, grade de tiles |
| `scripts/build_tile_plan.py` | plano de tiles: estratos (urbano / rural com edificações / rural vazio), sorteios, referência do OSM |
| `scripts/download_orthophotos.py` | download do WMS que retoma de onde parou (JPEG georreferenciado + world file) e aguenta quedas de rede |
| `scripts/make_annotation_sets.py` | sorteia os conjuntos de auditoria / dev / treino a partir do plano (semente fixa) |
| `scripts/make_prelabels.py` | pré-rótulos de dev/treino a partir do OSM + modelo sem ajuste |
| `scripts/annotate.py` | ferramenta de anotação (pontos na auditoria, caixa orientada em 2 cliques no dev/treino, alterna 2017/2020) |
| `scripts/fetch_offline_assets.py` | pesos e fontes para a VM sem internet |
| `scripts/train_obb.py` | ajuste fino (reaproveita a cabeça do DOTA, aumentação para imagem vertical) |
| `scripts/predict_obb.py` | inferência → CSV com centro em UTM, tamanho, marcas de núcleo / cidade |
| `scripts/evaluate_detections.py` | avaliação voltada à contagem (centros a até 5 m, só o núcleo), varredura de limiar, recortes de FP/FN |
| `scripts/estimate_count.py` | estimadores por diferença / razão / expansão, bootstrap estratificado, tabelas, GeoJSON |
| `scripts/simulate_estimator.py` | valida os estimadores em cidades sintéticas |
| `scripts/check_detections.py` | revisão de uma amostra aleatória das detecções da cidade (checagem de precisão) |
| `scripts/make_map.py` | mapas estático e interativo |

## Como rodar

### Instalação

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

- Python ≥ 3.10 (testado com 3.10 na máquina com GPU e 3.13 no notebook).
- Sem chaves de API nem variáveis de ambiente. Todas as fontes de dados
  (GeoSampa, IBGE, OpenStreetMap) são públicas e não pedem login.
- Para GPU, instale antes o PyTorch compatível com o seu driver CUDA
  ([pytorch.org](https://pytorch.org/get-started/locally/)). O treino e a
  inferência na cidade usaram uma V100.
- Rode todos os comandos a partir da raiz do repositório.

### Dependências

Todas em [`requirements.txt`](requirements.txt); as versões são as usadas para
produzir os resultados.

| Pacote | Para quê | Usado por | Testado |
|---|---|---|---|
| `numpy` | arrays, estimadores, bootstrap | quase todos os scripts | 2.3 |
| `requests` | WMS/WFS do GeoSampa, Overpass do OSM, limite do IBGE | `download_orthophotos`, `build_tile_plan`, `geo_common` | 2.32 |
| `shapely` ≥ 2.0 | grade de tiles, ponto em polígono, geometria das caixas | `geo_common`, `build_tile_plan`, `predict_obb`, `annotate`, ... | 2.2 |
| `pyproj` | UTM 23S (EPSG:31983) ↔ WGS84 | `geo_common`, `estimate_count`, `make_map` | 3.8 |
| `pillow` | tiles, montagem dos pedaços do WMS, recortes de erros | `download_orthophotos`, `evaluate_detections`, `annotate` | 11.3 |
| `matplotlib` | gráficos, mapas, janelas de anotação e revisão | `evaluate_detections`, `make_map`, `annotate`, `check_detections` | 3.10 |
| `ultralytics` 8.4.226 | treino e inferência do YOLO11-OBB | `train_obb`, `predict_obb`, `fetch_offline_assets` | 8.4.226 |
| `torch`, `torchvision` | backend de deep learning (instalado pelo ultralytics) | `train_obb`, `predict_obb` | 2.5.1 / 0.20.1 (máquina com GPU) |
| `polars` | gráficos das curvas de treino dentro do ultralytics | `train_obb` | 1.33 |

- **Ferramentas interativas** (`annotate.py`, `check_detections.py`) abrem uma
  janela do matplotlib com o backend Tk: no Linux instale o pacote do sistema
  `python3-tk` (ex.: `sudo apt install python3-tk`). O resto roda sem tela.
- **O que cada ponto de entrada precisa:** a demo (A) usa só `numpy`, `pyproj`,
  `pillow` e `matplotlib`; o modelo (B) acrescenta `ultralytics`, um
  PyTorch com CUDA e `polars`; o pipeline completo (C) acrescenta `requests` e
  acesso à internet.
- **Máquina com GPU sem internet:** os pacotes em `offline/wheels/` são
  instalados com `pip install --no-index --no-deps offline/wheels/*.whl` numa
  máquina que já tenha PyTorch, NumPy e OpenCV.

### Três pontos de entrada

| | O que reproduz | Precisa de | Tempo |
|---|---|---|---|
| **A. Demo** | a estimativa, a checagem de precisão e os mapas, a partir das predições da cidade que vêm no repositório | nada | ~15 s |
| **B. Modelo** | linha de base, ajuste fino e avaliação no dev, a partir dos tiles rotulados em `data/annotation/` | GPU | ~25 min |
| **C. Pipeline completo** | tudo, do plano de tiles aos mapas | internet, GPU, uma pessoa para rotular | ~10 h de download + rotulagem |

**A. Demo**

```
python3 scripts/demo.py                       # estimativa + checagem de precisão + mapas
python3 scripts/demo.py --detect --device 0   # + checkpoint nos 100 tiles do dev (GPU)
```

**B. Modelo (GPU, sem download)**

```
# linha de base sem ajuste (pesos do DOTA)
python3 scripts/predict_obb.py --weights offline/models/yolo11m-obb.pt \
    --images data/annotation/dev/images --out runs/baseline/yolo11m_dev.csv
python3 scripts/evaluate_detections.py --pred runs/baseline/yolo11m_dev.csv \
    --labels data/annotation/dev/labels --set dev --out runs/baseline/eval_m_dev
# ajuste fino (um --name novo preserva o checkpoint entregue, models/y11m_1024_best.pt)
python3 scripts/train_obb.py --weights offline/models/yolo11m-obb.pt \
    --name y11m_repro --imgsz 1024 --epochs 100 --batch 8 --device 0
python3 scripts/predict_obb.py --weights models/y11m_repro_best.pt \
    --images data/annotation/dev/images --out runs/finetuned/y11m_repro_dev.csv
python3 scripts/evaluate_detections.py --pred runs/finetuned/y11m_repro_dev.csv \
    --labels data/annotation/dev/labels --set dev --out runs/finetuned/eval_repro_dev
```

**C. Pipeline completo**

Cada etapa retoma de onde parou; as saídas e os logs vão para `data/` e `runs/`.
A etapa 4 é **manual de propósito**: os rótulos da auditoria são a verdade da
estimativa, então uma pessoa os faz. Os rótulos usados no resultado vêm no
repositório, então dá para pular a etapa 4.

```
# 1-3. plano e imagens (~10 h de download numa conexão lenta; retoma de onde parou)
python3 scripts/build_tile_plan.py
python3 scripts/download_orthophotos.py --plan data/tile_plan/tiles.csv --year 2017

# 4. conjuntos e rótulos (manual; pule para usar os rótulos do repositório)
python3 scripts/make_annotation_sets.py
for s in train dev; do                                         # pré-rótulos: OSM + modelo sem ajuste
  python3 scripts/predict_obb.py --weights offline/models/yolo11m-obb.pt \
      --images data/annotation/$s/images --out runs/prelabel/$s.csv
  python3 scripts/make_prelabels.py --set $s --pred runs/prelabel/$s.csv
done
python3 scripts/annotate.py --set audit                       # sem pré-rótulos, sem modelo
python3 scripts/download_orthophotos.py --plan data/tile_plan/tiles.csv --year 2020 \
    --res 0.1 --tile-px 3072 --out data/orthophotos_2020_10cm --only-set audit
python3 scripts/annotate.py --set audit --alt-images data/orthophotos_2020_10cm/tiles \
    --init-from labels --out-dir labels_reviewed
python3 scripts/annotate.py --set train --alt-images data/orthophotos_2020_10cm/tiles
python3 scripts/annotate.py --set dev   --alt-images data/orthophotos_2020_10cm/tiles

# 5-6. linha de base e ajuste fino (GPU): como no ponto de entrada B

# 7. inferência na cidade inteira (GPU, ~13 min numa V100)
python3 scripts/predict_obb.py --weights models/y11m_1024_best.pt \
    --images data/orthophotos_2017/tiles --out runs/city/y11m_city.csv

# 8. avaliação na auditoria, estimativa, checagens, mapas
python3 scripts/evaluate_detections.py --pred runs/city/y11m_city.csv \
    --labels data/annotation/audit/labels_adjudicated --set audit --threshold 0.70 \
    --images data/orthophotos_2017/tiles --out runs/city/eval_m_audit_adjudicated
python3 scripts/estimate_count.py --pred runs/city/y11m_city.csv \
    --labels data/annotation/audit/labels_adjudicated --threshold 0.70 \
    --out runs/city/estimate_adjudicated
python3 scripts/check_detections.py --pred runs/city/y11m_city.csv --threshold 0.70 --report
python3 scripts/make_map.py --estimate-dir runs/city/estimate_adjudicated
python3 scripts/simulate_estimator.py --reps 40 --out runs/simulation
```

A máquina com GPU usada aqui não tinha internet. `fetch_offline_assets.py` e os
pacotes em `offline/` são copiados com `rsync` e instalados com
`pip install --no-index --no-deps offline/wheels/*.whl`
(detalhes em [`docs/pt/pipeline.md`](docs/pt/pipeline.md#3-download-das-imagens)).

### Adaptando para outras entradas

- **Outro ano:** `download_orthophotos.py --year 2020` baixa o levantamento de
  2020; as etapas 7–8 dão então a contagem de 2020 (a auditoria deveria ser
  rotulada de novo nas imagens novas).
- **Outro limiar ou outra versão dos rótulos:** `--threshold` e `--labels` do
  `estimate_count.py`; não precisa rodar a GPU, porque as predições ficam
  guardadas a partir de score 0,05.
- **Outra cidade:** precisa do limite dela (`data/boundary/`) e de um WMS de
  ortofotos. Os estratos rural/urbano usam camadas de São Paulo (zonas do Plano
  Diretor e a camada de edificações do GeoSampa) e teriam de ser trocados.

## Guia de demonstração

```
python3 scripts/demo.py
```

Ele roda três etapas do pipeline real sobre os arquivos do repositório e grava
tudo em `runs/demo/`, sem mexer nos resultados entregues:

1. `estimate_count.py`: estimador por diferença e IC por bootstrap, a partir das
   1.348 detecções da cidade e dos 360 tiles da auditoria;
2. `check_detections.py --report`: as 200 detecções revistas à mão;
3. `make_map.py`: `runs/demo/courts_map.png` e `runs/demo/courts_map.html`.

Final esperado da saída:

```
================================================================
Outdoor tennis courts in São Paulo (2017): 1,486 (95% CI 1,320-1,706)
  expected (docs/report.md):         1,486 (95% CI 1,320-1,706)
Outputs: runs/demo/ (estimate/estimate.md, courts_map.html, ...)
================================================================
```

Com `--detect --device 0` ele também roda o checkpoint entregue nos 100 tiles
do dev e mostra o F1 (0,923 no relatório). Em CPU essa etapa é muito lenta.

### Onde olhar

| Pergunta | Evidência |
|---|---|
| Qual é o número e quanta certeza temos? | `runs/city/estimate_adjudicated/estimate.md`, `estimate.json`, `estimate.log`; antes da revisão: `runs/city/estimate_reviewed/` |
| Onde estão as quadras? | `docs/courts_map.html`, `docs/img/courts_map.png` |
| Quão bom é o detector? | dev: `runs/baseline/eval_*_dev`, `runs/finetuned/eval_*_dev` (metrics.json, pr_curve.png, errors/); auditoria: `runs/city/eval_m_audit_*` |
| Como foi treinado? | `runs/train/y11m_1024/` (args.yaml, results.csv, curvas, `train_summary.json`), `runs/y11m_1024.log` |
| Como foi a rodada na cidade? | `runs/city/y11m_city.log`, `runs/city_predict.log` |
| As detecções contadas são quadras de verdade? | `data/annotation/detection_check.csv` (200 detecções revistas), `runs/city/detection_check_report.txt` |
| O estimador é sem viés? | `docs/pt/pipeline.md` §8 (tabela da simulação; refazer com `simulate_estimator.py`) |
| Quanto trabalho de rotulagem houve? | `data/annotation/*/annotate_log.csv` (segundos por tile) |
| Como os tiles foram escolhidos? | `data/tile_plan/` (tiles.csv, summary.json, plan_map.png, plan.log), `data/annotation/sets.csv`, `make_sets.log` |

## Estrutura do repositório

```
README.md, README.pt.md   este arquivo (inglês / português)
requirements.txt
docs/                report.md, pipeline.md, annotation_guidelines.md (pt/: versões em português), mapas, figuras
scripts/             o pipeline (um script por etapa) e o demo.py
models/              y11m_1024_best.pt (escolhido), y11s_1024_best.pt
runs/                predições, avaliações, treinos, estimativas, logs
data/                limite, referências, plano de tiles, conjuntos de anotação (imagens + rótulos)
                     (as ortofotos da cidade podem ser baixadas de novo e não vêm junto)
offline/             pesos, fontes e pacotes para a máquina de GPU sem internet
```
