# Pipeline: Contagem de Quadras de Tênis Descobertas em São Paulo

> Versão em português de [`../pipeline.md`](../pipeline.md).
> Em caso de divergência, vale a versão em inglês (a da entrega).

**Pergunta.** Quantas quadras de tênis descobertas existem no município de São
Paulo?

**Formato da resposta.** Um número "exato" não é alcançável só com imagens, então
a entrega é uma **estimativa pontual com intervalo de confiança**: detectamos
quadras em ortofotos aéreas e corrigimos a contagem bruta com o erro medido
num conjunto de tiles sorteados e auditados à mão. "O que conta
como quadra" está fixado em [`annotation_guidelines.md`](annotation_guidelines.md).

---

## Visão geral

```mermaid
flowchart TD
    A[0. Prior: estimativa de Fermi + contagem do OSM] --> B
    B[1. Área e grade<br/>limite IBGE, tiles de 1024 px a 0,3 m] --> C
    C[2. Plano de tiles<br/>zona rural do PDE + camada de edificações<br/>estratos e amostras] --> D
    D[3. Download<br/>ortofotos GeoSampa 2017, WMS] --> E
    E[4. Anotação<br/>auditoria sorteada + conjunto dev] --> F
    F[5. Baseline<br/>YOLO-OBB pré-treinado no DOTA, sem treino] --> G
    G{Suficiente?} -- não --> H[6. Ajuste fino com rótulos de SP]
    H --> I
    G -- sim --> I[7. Inferência na cidade<br/>georreferência, deduplicação, limiar de score]
    I --> J[8. Estimativa<br/>estimador por diferença, estratos,<br/>IC por bootstrap, checagem de precisão]
    J --> K[9. Entregáveis<br/>mapas, README, relatório, logs]
```

| Etapa | Script | Roda em | Status |
|---|---|---|---|
| 0. Prior | `primeiropalpite.md` | — | feito |
| 1. Área e grade | `scripts/geo_common.py` | notebook | feito |
| 2. Plano de tiles | `scripts/build_tile_plan.py` | notebook | feito |
| 3. Download | `scripts/download_orthophotos.py` | notebook (a VM não tem internet) | feito (16.833 tiles de 2017; 2020 a 10 cm sob demanda) |
| 4. Anotação | `scripts/make_annotation_sets.py` + `scripts/annotate.py` | notebook | feito (auditoria 360, dev 100, treino 300) |
| 5. Baseline | `scripts/predict_obb.py` + `scripts/evaluate_detections.py` | VM (V100) | feito (F1 no dev 0,761) |
| 6. Ajuste fino | `scripts/make_prelabels.py` + `scripts/train_obb.py` | notebook + VM | feito (F1 no dev 0,923) |
| 7. Inferência | `scripts/predict_obb.py` | VM (V100) | feito (1.348 detecções) |
| 8. Estimativa | `scripts/estimate_count.py` (+ `simulate_estimator.py`, `check_detections.py`) | notebook | feito (1.486, IC 95 % 1.320–1.706) |
| 9. Entregáveis | `README.pt.md`, `docs/pt/report.md`, `scripts/make_map.py` | notebook | feito |

Resultados, decisões e limitações: [`report.md`](report.md).

---

## 0. Prior (checagem de sanidade, antes de qualquer experimento)

- Decomposição de Fermi por tipo de local (clubes, condomínios, casas, escolas,
  parques), chegando a um **valor central** e uma faixa plausível.
- Âncora verificável: **640 quadras de tênis estão mapeadas no OpenStreetMap**
  dentro do município (Overpass, 03/12/2026). O OSM é sabidamente incompleto no
  Brasil, então espera-se um número real bem maior.
- A estimativa final por visão computacional é comparada com as duas;
  diferenças grandes precisam ser explicadas.

## 1. Área de interesse e grade de tiles

- **Limite:** polígono oficial do IBGE (código 3550308), 1.521,2 km²,
  reprojetado para **SIRGAS 2000 / UTM 23S (EPSG:31983)**, a projeção nativa das
  ortofotos (em metros, então distâncias e áreas saem em metros).
- **Tiles:** 1024 × 1024 px a **0,3 m/px** = 307,2 m. A área de jogo de uma
  quadra (23,8 × 11 m) vira ≈ 79 × 37 px: bem visível e perto da escala do
  dataset DOTA, onde o detector pré-treinado foi treinado.
- **Sobreposição de 40 m** (> 26 m, a diagonal da área de jogo), então toda
  quadra cabe inteira em pelo menos um tile.
- **Regra do núcleo contra contagem dupla:** cada tile tem um *núcleo* de
  267,2 m × 267,2 m que não se sobrepõe a nenhum outro (o quadrado inferior
  esquerdo). Os núcleos dividem o plano sem sobras; uma quadra só conta no tile
  cujo núcleo contém o centro dela.
- Grade ancorada em (0, 0) no UTM, então o id de cada tile é o mesmo em
  qualquer execução.
- Resultado: **22.182 tiles** tocam o município.

## 2. Plano de tiles: estratos e amostras

Objetivo: gastar download e processamento onde pode haver quadras, sem
descartar nada às escondidas.

- **Marca de edificação:** um tile é "vazio" se a camada oficial de edificações
  da Prefeitura (GeoSampa `edificacao`, ~2,8 milhões de contornos) não tem
  nenhuma construção a menos de 100 m dele. Consultado por WFS (`count=1`,
  ~1–2 s por consulta, com cache e retomada), primeiro em blocos de 8 × 8 tiles,
  depois tile a tile.
- **Evidência para os 100 m:** distância de cada uma das 640 quadras do OSM até
  a edificação mais próxima: 389 encostadas, 213 ≤ 25 m, 28 ≤ 50 m, 7 ≤ 100 m
  (637/640 = 99,5 % dentro de 100 m), 3 a mais de 500 m.
- **A camada de edificações tem buracos.** As 3 quadras "a mais de 500 m" foram
  conferidas na ortofoto: um bairro denso no norte com duas quadras de saibro e
  um sítio com quadra no sul, ambos com construções visíveis que faltam na
  camada. Por isso "vazio" **não** é usado para descartar tiles, só para definir
  um estrato de baixa probabilidade.
- **Estratos** (pelo centro do tile e pela Zona Rural do Plano Diretor de 2014,
  GeoSampa `pde2014_v_zu_zr_01a_map`):

| Estrato | Tiles N | Baixados n | Tratamento |
|---|---|---|---|
| Zona urbana (com ou sem edificação na camada) | 16.147 | 16.147 | processado inteiro |
| Rural, com edificações | 818 | 164 (20 %) | amostra aleatória simples |
| Rural, vazio (mata, represas) | 5.217 | 522 (10 %) | amostra aleatória simples |
| **Total** | **22.182** | **16.833** | |

- As amostras usam semente fixa (42), então o plano é reprodutível.
- Se nenhuma quadra aparecer num estrato amostrado, a **regra de três** limita o
  número de tiles com quadra a 3·N/n (95 %), supondo que o detector as acharia:
  ≈ 30 no rural vazio (0 detecções em 522 tiles). Ela não vale para o rural com
  edificações, que teve uma detecção (falsa).
- Saídas em `data/tile_plan/`: `tiles.csv` (uma linha por tile: bbox, núcleo,
  estrato, marca de edificação, status), `osm_courts.csv`, `summary.json`,
  `plan_map.png`, `plan.log`.

## 3. Download das imagens

- **Fonte:** WMS de raster do GeoSampa (Prefeitura de São Paulo), público, sem
  login. Dois levantamentos foram avaliados:

| Camada | Ano | Resolução nativa | Velocidade do servidor (8 workers) | Observação |
|---|---|---|---|---|
| `ORTO_RGB_2020` | 2020 | 10 cm | ~7,5 s/tile | ortofoto verdadeira |
| `Orto_PMD_RGB_2017` | 2017 | ~10–12 cm | ~2–4 s/tile | prédios altos "tombados", sombras mais longas |

- **Decisão: 2017 para a cidade inteira** (≈ 10 h contra ≈ 35 h; as quadras
  aparecem igualmente bem). 2020 a 10 cm só foi baixado onde uma pessoa
  precisava para decidir quadras duvidosas (revisão da auditoria e 81 tiles de
  treino/dev); a mudança 2017 → 2020 não foi medida.
- Cada tile é salvo como JPEG + world file (`.jgw`) + `.prj`, então cada pixel
  tem coordenada UTM e os tiles abrem direto no QGIS.
- Feito para rodar sozinho por horas: retoma de onde parou (gravação atômica,
  pula o que existe), espera quedas de internet e sobrecarga do servidor
  (HTTP 429/5xx) sem desistir, rodadas extras para tiles que falharam, Ctrl+C
  limpo, `manifest.csv` + `download.log`.
- A VM (V100) não acessa esses serviços: os tiles são baixados no notebook e
  copiados com `scp`/`rsync`.

**Preparação da VM (sem internet).** Tudo sai do notebook:
1. `python3 scripts/fetch_offline_assets.py` → `offline/models/*.pt` (pesos
   DOTA) e `offline/fonts/` (fontes que o Ultralytics usa nos gráficos).
2. Pacotes em `offline/wheels/`: `ultralytics`, `ultralytics-thop`,
   `nvidia-ml-py`, `polars` 1.33.1 (necessário no fim do treino, para os
   gráficos de resultado).
3. `scp -r offline data scripts ...` para a VM, depois instalar sem resolver
   dependências (PyTorch, NumPy, OpenCV etc. já devem existir na VM; usamos o
   `polars` 1.33.1 porque o pacote dele funciona em qualquer Python ≥ 3.9):
   `pip install --no-index --no-deps offline/wheels/*.whl`. As fontes são
   copiadas pelo próprio `train_obb.py`.

## 4. Anotação

Regras: [`annotation_guidelines.md`](annotation_guidelines.md). Ferramenta:
`scripts/annotate.py` (matplotlib, nada para instalar, grava YOLO-OBB direto,
retoma de onde parou, registra os segundos por tile em
`<conjunto>/annotate_log.csv`). Dois modos, porque os conjuntos precisam de
coisas diferentes:

- **pontos (auditoria):** um clique no centro de cada quadra. A auditoria só
  serve para contar (casamento por centro a até 5 m, só no núcleo), então
  desenhar caixa custaria tempo sem acrescentar nada; uma caixa fixa de
  23,8 × 11 m é gravada em volta do clique para manter um formato só.
- **caixas (dev, treino):** dois cliques no meio das duas linhas de fundo. O
  comprimento e o ângulo saem dos cliques, a largura da proporção fixa da quadra
  (10,97 / 23,77), então uma quadra custa dois cliques em vez de quatro cantos.
  Os pré-rótulos aparecem e são editados ali mesmo.

Rótulos: `0 tennis_court`,
`1 tennis_court_multiuso`, `2 tennis_court_uncertain`
(`data/annotation/classes.txt`).

`scripts/make_annotation_sets.py` sorteia os conjuntos a partir do **plano** (e
não dos tiles já baixados, porque o download vai de sul para norte e
enviesaria a amostra), com semente fixa, e copia as imagens conforme chegam
(pode rodar de novo depois do download; um `sets.csv` existente nunca é
sorteado de novo).

| Conjunto | Seleção | Tamanho | Usado para |
|---|---|---|---|
| **Auditoria** | sorteio: 300 urbanos + 30 rurais com edificação + 30 rurais vazios | 360 tiles | precisão/recall finais e correção da contagem; **nunca** usado para ajustar nada. Os rurais servem sobretudo para medir falsos positivos em mata/água |
| **Dev** | 80 tiles urbanos cujo núcleo tem uma quadra do OSM + 20 tiles urbanos sorteados | 100 tiles | limiares, filtros, escolha do modelo |
| **Treino** | 200 tiles urbanos cujo núcleo tem quadra do OSM + 100 urbanos sorteados, sem sobreposição com auditoria/dev | 300 tiles | ajuste fino (etapa 6) |

- A auditoria é rotulada **antes** de rodar qualquer modelo nela, e **sem
  pré-rótulos**: ancorar o anotador no OSM (que não tem muitas quadras)
  inflaria o recall medido.
- Dev e treino recebem **pré-rótulos** para poupar tempo, feitos por
  `scripts/make_prelabels.py` a partir de duas fontes fracas: as detecções do
  modelo pronto (score ≥ 0,25; caixas justas, mas recall baixo) e os polígonos do
  OSM (retângulo rotacionado mínimo; acham quadras que o modelo perde, mas são
  largos, e o OSM muitas vezes desenha um polígono só em volta de um grupo de
  quadras). Uma caixa do OSM só entra se não contiver nenhuma detecção do modelo
  e nenhuma estiver a menos de 10 m. O resultado vai para `<conjunto>/labels_pre/`;
  o anotador corrige e salva os rótulos finais em `<conjunto>/labels/`.
- **Todo tile revisado ganha um arquivo de rótulo, vazio se não tiver quadra.**
  O treino só usa tiles com arquivo de rótulo: tile não revisado não é negativo.

**Fluxo de anotação (notebook):**

```
python3 scripts/make_annotation_sets.py            # rodar de novo conforme os tiles chegam
python3 scripts/predict_obb.py --weights offline/models/yolo11m-obb.pt --device cpu \
    --images data/annotation/train/images --out runs/prelabel/train.csv
python3 scripts/make_prelabels.py --set train --pred runs/prelabel/train.csv
python3 scripts/annotate.py --set audit        # primeiro, sem modelo e sem pré-rótulos
# revisar a auditoria com a ortofoto 2020 de 10 cm (t alterna 2017/2020)
python3 scripts/download_orthophotos.py --plan data/tile_plan/tiles.csv --year 2020 \
    --only-set audit --res 0.1 --tile-px 3072 --out data/orthophotos_2020_10cm
python3 scripts/annotate.py --set audit --alt-images data/orthophotos_2020_10cm/tiles \
    --init-from labels --out-dir labels_reviewed
python3 scripts/annotate.py --set train
python3 scripts/annotate.py --set dev
# planejado, não feito: re-rótulo cego de 10 % da auditoria (concordância)
# python3 scripts/annotate.py --set audit --sample 0.1 --out-dir labels_recheck
```

## 5. Baseline: YOLO-OBB pré-treinado, sem treino

- Pesos YOLO-OBB do Ultralytics pré-treinados no **DOTA v1**, que tem a classe
  *tennis court*: um detector funcionando sem nenhum treino. Testados:
  `yolo11s-obb` e `yolo11m-obb` (baixados por
  `scripts/fetch_offline_assets.py`); modelos maiores não foram rodados.
- **Por que caixa orientada:** as quadras aparecem em qualquer ângulo; uma
  caixa alinhada aos eixos em volta de uma quadra girada pega também as
  vizinhas, o que quebra a contagem "uma caixa por quadra" em clubes com
  quadras lado a lado. A OBB também dá comprimento e largura em metros.
- **Por que começar sem treino:** é a referência honesta mais barata. Se o
  modelo pronto já tiver precisão e recall altos no dev, não precisa de
  ajuste fino; se não tiver, a análise de erros diz o que os dados de treino
  precisam conter.
- Inferência nos tiles de dev e auditoria em 1024 px (tamanho nativo do tile,
  sem redimensionar), só com a classe de tênis; varre-se o limiar de confiança.
- `scripts/predict_obb.py` roda o modelo **uma vez, com confiança baixa
  (0,05)**, e guarda cada detecção de tênis com o centro em UTM, tamanho,
  proporção e as marcas `in_core` / `in_city`. Limiares e filtros são aplicados
  depois, então ajustar nunca exige rodar a GPU de novo. Retoma de onde parou.
- `scripts/evaluate_detections.py`: uma detecção corresponde a uma quadra
  rotulada se os centros estão a menos de **5 m** (pensado para contagem,
  guloso, um-para-um por score); só objetos com centro no **núcleo** do tile
  entram na conta, ou seja, a mesma regra da contagem final. Rótulos
  `uncertain` são região ignorada por padrão (nem acerto nem perda; há opção
  para contá-los). Gera a varredura de limiar com precisão, recall, F1 e a razão
  entre contagem prevista e real, a curva PR, os erros por tile e **recortes de
  cada falso positivo e falso negativo** para a análise de erros.
- Análise de erros: agrupar falsos positivos (padel, poliesportiva, piscina,
  telhado, estacionamento) e falsos negativos (sombra, árvore, saibro desbotado,
  borda do tile) a partir dos recortes.
- Filtros geométricos (área, proporção) foram planejados, mas não aplicados: a
  rodada final usa só o limiar de score (`estimate.json`, `filters`).

**Comandos (VM):**

```
python3 scripts/predict_obb.py --weights offline/models/yolo11m-obb.pt --half \
    --images data/annotation/dev/images --out runs/baseline/yolo11m_dev.csv
python3 scripts/evaluate_detections.py --set dev --pred runs/baseline/yolo11m_dev.csv \
    --labels data/annotation/dev/labels --out runs/baseline/eval_m_dev
```

## 6. Ajuste fino

`scripts/train_obb.py` (VM). O porquê de cada escolha:

- **Partir dos pesos DOTA:** sem treino, as caixas são precisas mas o recall é
  baixo; as features servem e precisam ser adaptadas a São Paulo (saibro,
  quadras verdes, cores de 2017, sombras de torres).
- **Reaproveitar a cabeça do DOTA:** os rótulos são gravados como a classe 4 do
  DOTA ("tennis court") em vez de uma classe nova, então os pesos de
  classificação de quadra de tênis são mantidos, não reiniciados; isso importa
  com poucas centenas de tiles rotulados. `--new-head` é a ablação.
- **As três classes de rótulo são positivas** (pelo guia todas são quadras); as
  marcações só importam para o relatório.
- **Augmentação para imagem vista de cima:** qualquer rotação (`degrees=180`) e
  os dois espelhamentos, porque "para cima" não existe de cima; pouca variação
  de escala (±25 %), já que a quadra tem tamanho fixo numa resolução fixa;
  mosaic, desligado nas 10 últimas épocas.
- **Negativos difíceis de graça:** padel, basquete e futsal nos tiles de treino
  ficam sem rótulo, como fundo.
- **Validação = conjunto dev** (escolha do checkpoint, parada antecipada,
  paciência 25); a auditoria nunca é vista.
- AdamW, lr0 0,002 com decaimento cosseno (suave: é ajuste fino, não treino do
  zero); V100 com AMP fp16 (Volta não tem bf16); semente fixa, determinístico.
- **Comparados no dev:** `yolo11s` × `yolo11m`, ambos a 1024 px; o `yolo11m` foi
  escolhido (F1 no dev 0,923). A entrada de 1536 px e a ablação `--new-head` não
  foram rodadas.
- **Ressalva:** os tiles de treino e dev não se repetem, mas tiles vizinhos se
  sobrepõem; 17 das 115 quadras avaliadas no dev aparecem também numa imagem de
  treino, então as métricas do dev são otimistas (ver [`report.md`](report.md) §4).
- Saída: run do Ultralytics (`results.csv`, curvas, lotes), `train_summary.json`
  (contagem do dataset por rótulo, métricas da melhor época, tempo) e
  `models/<nome>_best.pt`.

```
python3 scripts/train_obb.py --weights offline/models/yolo11m-obb.pt \
    --name y11m_1024 --imgsz 1024 --epochs 100 --batch 8
python3 scripts/predict_obb.py --weights models/y11m_1024_best.pt --half \
    --images data/annotation/dev/images --out runs/finetuned/y11m_dev.csv
python3 scripts/evaluate_detections.py --set dev --pred runs/finetuned/y11m_dev.csv \
    --labels data/annotation/dev/labels --out runs/finetuned/eval_m_dev
```

## 7. Inferência na cidade e pós-processamento

1. Rodar o modelo escolhido nos 16.833 tiles baixados.
2. Pixel → UTM pelo world file de cada tile.
3. Manter uma detecção só se o centro estiver no **núcleo** do tile (remove as
   duplicatas da sobreposição de 40 m) e dentro do município.
4. Limiar de score 0,70 (escolhido no dev). Os filtros geométricos foram
   planejados, mas não aplicados.
5. Saída: `runs/city/y11m_city.csv` (uma linha por detecção: centro em UTM, OBB,
   score, tamanho, tile, marcas de núcleo / cidade); o `estimate_count.py` grava
   as detecções contadas em GeoJSON para o mapa.

## 8. Estimativa e incerteza

`scripts/estimate_count.py`. Por estrato s: N_s tiles na cidade, n_s
processados, D_s detecções filtradas nos núcleos dos tiles processados; nos
tiles da auditoria daquele estrato, x_i = quadras previstas e y_i = quadras
verdadeiras no núcleo de cada tile.

- **Principal: estimador de diferença, por estrato**
  total_s = N_s × ( D_s / n_s + média na auditoria de (y_i − x_i) ),
  ou seja, a contagem do modelo por tile mais a correção média por tile medida
  onde a verdade é conhecida. Sem viés pelo desenho amostral, qualquer que seja
  o detector (em relação aos rótulos da auditoria), e com a variância dos resíduos y − x (pequena quando o modelo
  acompanha a verdade).
- **Secundário: estimador de razão**, a correção intuitiva "precisão / recall":
  c_s = Σy / Σx = (TP+FN)/(TP+FP) = precisão/recall,
  total_s = N_s × D_s / n_s × c_s. Tem viés para cima com quadras raras e
  agrupadas (E[1/X] > 1/E[X]).
- **Checagem: estimador de expansão**, sem modelo: total_s = N_s × média(y_i).
  Sem viés, mas bem mais ruidoso.
- **Cada estrato usa a sua própria auditoria.** Em mata e água quase toda
  detecção é falso positivo; corrigi-las com a precisão/recall da cidade as
  multiplica em vez de removê-las.
- **Intervalo de confiança:** bootstrap estratificado (2000 réplicas)
  reamostrando tiles, não quadras, porque as quadras se agrupam em clubes: os
  tiles da auditoria dentro de cada estrato e os tiles amostrados dos estratos
  rurais.
- **Definições (sensibilidade):** principal = tennis_court + multiuso +
  uncertain (como no guia); no_uncertain; strict (só tennis_court).
- **2017 → 2020 (planejado, não feito):** rotular de novo os tiles da auditoria
  nas imagens de 2020; fator de mudança f = Σ verdadeiras 2020 / Σ verdadeiras 2017 (bootstrap
  conjunto), estimativa 2020 = estimativa 2017 × f.
- Saídas: `estimate.json`, `estimate.md` (tabelas do relatório),
  `audit_tiles.csv`, `detections.geojson` (para o mapa).

**Validado por simulação antes de usar** (`scripts/simulate_estimator.py`):
cidades sintéticas sobre o plano de tiles e o desenho de auditoria reais,
quadras agrupadas (binomial negativa), detector com recall de 60 % e 0,04 falso
positivo por tile, 40 cidades:

| Estimador | Erro relativo médio (e.p.) | DP | Cobertura do IC 95 % | Largura média do IC |
|---|---|---|---|---|
| **diferença** | **+1,7 % (1,4 %)** | 8,7 % | **0,97** | **41 %** |
| razão | +4,7 % (1,5 %) | 9,7 % | 0,95 | 44 % |
| expansão | −0,5 % (2,4 %) | 14,9 % | 0,97 | 61 % |

A primeira versão (estimador de razão com correção agregada para os estratos
rurais) tinha **viés de +11 %** e cobertura de 90 %: a simulação encontrou o
problema, e foi assim que o estimador de diferença por estrato foi escolhido.

**Limites desta simulação.** A cidade sintética é mais densa que a real (~0,25
contra ~0,09 quadras por tile urbano, ou seja, ~75 em vez de ~11 quadras na
auditoria), os erros do detector não dependem de clubes, e 40 réplicas medem a
cobertura com ±0,03. Ela valida o viés, não a cobertura do IC no caso real,
mais esparso.

```
python3 scripts/estimate_count.py --pred runs/city/y11m_city.csv \
    --labels data/annotation/audit/labels_adjudicated --threshold 0.70 \
    --out runs/city/estimate_adjudicated
python3 scripts/simulate_estimator.py --reps 40 --out runs/simulation
```

## 9. Entregáveis

- Mapas estático e interativo das detecções contadas (`scripts/make_map.py`:
  `docs/img/courts_map.png`, `docs/courts_map.html` em Leaflet). A contagem por
  subprefeitura não foi feita.
- `README.md` / `README.pt.md` no formato dos guidelines do desafio: visão geral,
  arquitetura, como rodar (demo rápida e o pipeline completo como sequência de
  comandos), guia de demonstração.
- `docs/pt/report.md`: resultados, decisões, limitações.
- Logs, configs, gráficos e os checkpoints dos modelos (`models/`, `runs/`).

---

## Limitações conhecidas

A lista completa, incluindo o tamanho da auditoria e o vazamento no dev, está
no [`report.md`](report.md) §7.

- **Data das imagens:** 2017; a cidade mudou desde então.
- **Quadras cobertas:** invisíveis de cima por construção; coberturas
  translúcidas e balões são excluídos pela regra, não detectados.
- **Buracos na camada de edificações:** medidos com as quadras do OSM; tratados
  com amostragem em vez de exclusão.
- **OSM como rótulo fraco:** incompleto e às vezes desatualizado (quadras que
  não existem mais, locais construídos depois de 2017); nunca usado como
  verdade.
- **Prédios tombados em 2017:** torres altas aparecem inclinadas e projetam
  sombras longas, o que pode esconder quadras em áreas densas de prédios.

## Estrutura do repositório

```
cloudwalk2/
├── README.md                        # inglês
├── README.pt.md                     # português
├── requirements.txt
├── docs/
│   ├── report.md                    # resultados, decisões, limitações
│   ├── pipeline.md
│   ├── annotation_guidelines.md
│   ├── courts_map.html              # mapa interativo
│   ├── pt/                          # versões em português (report, pipeline, guidelines)
│   └── img/
├── scripts/
│   ├── demo.py                      # demo em um comando (estimativa, checagem, mapas)
│   ├── geo_common.py                # projeção, limite, grade
│   ├── build_tile_plan.py           # estratos e amostras
│   ├── download_orthophotos.py      # download resiliente do WMS
│   ├── make_annotation_sets.py      # sorteio auditoria / dev / treino, pré-rótulos OSM
│   ├── fetch_offline_assets.py      # pesos + fontes para a VM sem internet
│   ├── predict_obb.py               # inferência YOLO-OBB → CSV georreferenciado
│   ├── evaluate_detections.py       # varredura P/R/F1, curva PR, recortes FP/FN
│   ├── make_prelabels.py            # pré-rótulos modelo + OSM para anotar
│   ├── annotate.py                  # ferramenta de anotação (pontos na auditoria, caixa em 2 cliques)
│   ├── train_obb.py                 # ajuste fino com rótulos de São Paulo
│   ├── estimate_count.py            # diferença / razão / expansão + bootstrap
│   ├── check_detections.py          # checagem de precisão numa amostra das detecções
│   ├── make_map.py                  # mapas estático e interativo
│   └── simulate_estimator.py        # valida o estimador em cidades sintéticas
├── models/                          # checkpoints ajustados
├── runs/                            # predições, avaliações, treinos, estimativas, logs
└── data/                            # ortofotos fora do repositório (grandes)
    ├── boundary/  reference/
    ├── tile_plan/
    ├── orthophotos_2017/
    └── annotation/                  # sets.csv, classes.txt, {audit,dev,train}/
```
