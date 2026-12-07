# Relatório: quadras de tênis descobertas em São Paulo

[English](../report.md) | **Português**

**Resultado.** Cerca de **1.490 quadras de tênis descobertas** no município de
São Paulo (estimativa pontual 1.486, **IC 95 % 1.320–1.706**), nas ortofotos
aéreas de 2017. Contando só as quadras exclusivas de tênis, sem as
poliesportivas pintadas com linhas de tênis: 1.217 (1.038–1.352).

**Faixa conservadora: 1.124–1.724.** É o intervalo de antes de reexaminar as
discordâncias da auditoria (seção 6). Essa revisão foi feita depois de ver a
saída do modelo, e todas as mudanças favoreceram o modelo; por isso este
intervalo, mais largo, é o mais seguro para citar.

Este documento explica o que foi feito, por quê, o que as evidências dizem e o
que ainda é fraco. A descrição técnica etapa por etapa está em
[`pipeline.md`](pipeline.md); a definição de quadra está em
[`annotation_guidelines.md`](annotation_guidelines.md).

---

## 1. Enquadramento da pergunta

- **"Exato" não é observável.** Vistas de cima, quadras cobertas são
  invisíveis, árvores e sombras de prédios escondem algumas, e as
  poliesportivas são ambíguas. Não existe cadastro público de quadras (o
  OpenStreetMap tem 640 dentro da cidade e é sabidamente incompleto). A resposta
  defensável é uma **estimativa com incerteza honesta**, mais uma definição clara
  do que foi contado.
- **Definição** (fixada antes de rotular): uma superfície descoberta marcada
  para tênis. Inclui **poliesportivas** só se as linhas de tênis forem visíveis:
  a linha central de saque saindo da rede e formando o T com a linha de saque,
  ou os corredores de duplas. Quadras só com círculo central ou garrafões de
  basquete não são de tênis. A estimativa é dada para três definições
  (principal, sem incertas, estrita), para o leitor escolher.
- **Prior** (antes de qualquer experimento, [`primeiropalpite.md`](../../primeiropalpite.md)):
  um limite de Fermi de 10 a 100.000 e um palpite de 100 a 1.000. O resultado,
  ~1.500, fica um pouco acima dessa faixa: clubes e condomínios têm mais quadras
  do que eu imaginava, e o OSM (640) deixa de fora mais da metade.

## 2. Desenho

**Por que detecção mais correção estatística.** Um detector sozinho tem viés
(perde algumas quadras e inventa outras), e contar a cidade à mão (22.000 tiles)
não é viável. Uma amostra aleatória auditada sozinha é sem viés, mas muito
ruidosa, porque quadras são raras e se concentram em clubes. Combinar os dois é
metodologia padrão de amostragem (*estimação assistida por modelo*): o modelo
dá uma contagem em todos os tiles, e uma amostra aleatória de tiles rotulados à
mão mede o erro do modelo, que é então somado de volta.

**Grade e estratos.** Tiles de 1024 px a 0,3 m/px (uma quadra tem ~79 × 37 px,
dentro da faixa de tamanhos de objeto do DOTA), com 40 m de sobreposição e um
núcleo sem sobreposição por tile, contra contagem dupla. Os tiles urbanos são
processados todos; os rurais são sorteados (não descartados). A camada de
edificações usada para marcar tiles "vazios" tem buracos, verificados com as
quadras do OSM, então ela serve para estratificar, nunca para excluir.

**Imagens.** Levantamento de 2017 para a cidade inteira: o de 2020 renderiza
3–4× mais devagar no servidor público (≈35 h contra ≈10 h), e a 0,3 m as quadras
aparecem igual. As imagens de 2020 a 10 cm só foram baixadas onde uma pessoa
precisava delas para decidir quadras duvidosas.

**Conjuntos.** Auditoria: 360 tiles sorteados (300 urbanos, 30 + 30 rurais),
rotulados primeiro, sem pré-rótulos nem modelo, e nunca usados para ajuste. Dev
(100 tiles, 80 % em volta de quadras do OSM) para escolher modelo e limiar;
treino (300 tiles, 2/3 em volta de quadras do OSM) para o ajuste fino. Dev e
treino são enriquecidos com quadras de propósito: há só ~0,09 quadras
detectadas por tile urbano, e a maioria dos tiles não tem nenhuma.

## 3. Rotulagem

| Conjunto | Tiles | Tiles com quadras | Quadras (tênis / poliesportiva / incerta) | Tempo |
|---|---|---|---|---|
| Auditoria | 360 | 13 | 8 / 5 / 1 (após a revisão da seção 6: 10 / 4 / 1) | 52 + 76 + 18 min |
| Treino | 300 | 170 | 538 / 18 / 1 | 121 min |
| Dev | 100 | 67 | 135 / 5 / 13 | 30 min |

Das 15 quadras da auditoria, 11 têm o centro no núcleo de um tile; são elas
que o estimador usa (seção 6).

- **Ferramenta.** `annotate.py` foi escrito para esta tarefa: pontos na
  auditoria (para contar, só o centro importa), caixas orientadas em 2 cliques
  no treino/dev, alternância 2017/2020, retomada de onde parou e tempo
  registrado por tile.
- **Achado: uma olhada só nas imagens de 2017 não é confiável para uma
  pessoa.** Das 18 marcações da primeira passada da auditoria, só 4
  sobreviveram à revisão nas imagens de 2020 a 10 cm; 3 das removidas estavam
  marcadas como certas (quadras de futsal e basquete). A revisão também achou
  **10 quadras perdidas na primeira vez**, todas já existentes em 2017: 14
  quadras no total. A partir daí, as imagens de 2020 foram usadas para toda
  quadra duvidosa em todos os conjuntos (81 tiles de treino/dev, baixados sob
  demanda).
- **A verdade é 2017.** Uma quadra construída depois de 2017 não conta; uma
  demolida depois de 2017 é julgada pela imagem de 2017.

## 4. Detector

YOLO11-OBB pré-treinado no DOTA v1, cujas 15 classes incluem *tennis court*.
Caixas orientadas separam quadras vizinhas em clubes e dão comprimento e
largura em metros.

**Como o ajuste fino foi feito** (`scripts/train_obb.py`; configuração completa
em `runs/train/y11m_1024/args.yaml`):

- **Dados.** Os 300 tiles de treino (557 quadras; 130 tiles sem quadra entram
  como fundo puro) são usados para ajustar o modelo. Os 100 tiles do dev servem
  de validação ao fim de cada época. A auditoria nunca é usada.
- **Rótulos.** As três classes de rótulo (tênis, poliesportiva, incerta) são
  positivas. Elas são escritas como a classe 4 do DOTA (*tennis court*), então a
  cabeça pré-treinada, que já reconhece quadras de tênis, é mantida em vez de
  inicializar uma nova. É uma escolha de projeto; a alternativa (`--new-head`)
  não foi rodada.
- **Aumentação.** Qualquer rotação e os dois espelhamentos, já que imagem aérea
  não tem "para cima"; escala de ±25 %; mosaico, desligado nas últimas 10 épocas;
  variação de cor padrão.
- **Otimização.** AdamW, taxa de aprendizado inicial 0,002 com decaimento
  cosseno, batch 8, 1024 px, 100 épocas (paciência 25), precisão mista numa
  V100, semente 0.
- **Checkpoint.** O `best.pt` é a época com a melhor nota de validação no dev.

**Resultados no dev** com a métrica de contagem: uma detecção casa com uma
quadra se os centros estão a até 5 m, só os núcleos dos tiles contam e quadras
incertas são ignoradas. 5 m é bem menos que os 14–18 m entre os centros de
quadras lado a lado, então uma caixa que cobre duas quadras não casa com
nenhuma.

| Modelo | F1 | Precisão | Recall | Perdidas | Falsas | Limiar |
|---|---|---|---|---|---|---|
| YOLO11s, DOTA sem ajuste | 0,728 | 0,887 | 0,617 | 44 | 9 | 0,25 |
| YOLO11m, DOTA sem ajuste | 0,761 | 0,806 | 0,722 | 32 | 20 | 0,15 |
| YOLO11s ajustado | 0,908 | 0,912 | 0,904 | 11 | 10 | 0,50 |
| **YOLO11m ajustado (escolhido)** | **0,923** | 0,908 | **0,939** | **7** | 11 | **0,70** |

Métricas do Ultralytics para o modelo escolhido, no dev (todas as classes de
rótulo como positivas): mAP50 0,934, mAP50-95 0,721. O treino levou 18 min; a
melhor época (81) ficou perto do fim, então treinar mais talvez ganhe um pouco.
O YOLO11s parou cedo na época 64 (melhor na 39).

**Os números do dev são otimistas, e não só um pouco.**

- O dev escolheu o checkpoint, o modelo e o limiar.
- O dev foi sorteado principalmente em volta de quadras de clubes do OSM, que
  são as mais fáceis.
- Os tiles de treino e dev não se repetem, mas tiles vizinhos se sobrepõem:
  17 das 115 quadras avaliadas no dev (15 %) aparecem também, rotuladas, dentro
  de uma imagem de treino.

A medida sem viés é a auditoria, e nenhuma das 11 quadras avaliadas na
auditoria aparece em imagem de treino. O ganho do ajuste fino (F1 no dev
0,76 → 0,92) é muito maior que esses efeitos. A diferença entre 11m e 11s (7
contra 11 quadras perdidas) está dentro do ruído: o 11m foi escolhido pelo
recall.

**Limiar.** No dev, o F1 é quase plano entre 0,25 e 0,75 (0,90–0,92), e acima
disso as notas saturam: os verdadeiros positivos caem de 108 em 0,70 para 91 em
0,80 e 28 em 0,85. O estimador por diferença corrige o viés da contagem em
qualquer limiar fixo, então o limiar só muda a variância. Um limiar na parte
plana, longe desse precipício, seria mais robusto.

## 5. Contagem na cidade

O modelo escolhido rodou nos 16.833 tiles baixados em 13 minutos (21,8
tiles/s). Depois do limiar (0,70), da regra do núcleo e do limite da cidade:
**1.348 detecções**, 1.347 urbanas, 1 rural (uma quadra de futsal num tile da
auditoria) e 0 em mata e represas.

As detecções são muito agrupadas: 46 % delas (622) estão em só 135 tiles com 3
ou mais quadras (clubes e condomínios).

## 6. Estimativa

**Estimador por diferença, em cada estrato s:**
`total_s = N_s × ( D_s / n_s + média, nos tiles da auditoria, de (verdade − predito) )`:
a contagem do modelo por tile mais o erro médio por tile, medido onde a verdade
é conhecida.

- **Sem viés.** Na média de todas as auditorias aleatórias possíveis, ele acerta
  o total verdadeiro, sejam quais forem os erros do detector. A variância dele é
  a dos erros por tile, pequena quando o modelo é bom.
- **Em relação aos rótulos.** "Verdade" quer dizer os rótulos da auditoria: uma
  quadra que o modelo e o rotulador perderam nunca é corrigida, então a
  estimativa tende a ficar baixa.
- **IC.** Vem de um bootstrap estratificado de tiles, não de quadras, porque as
  quadras se agrupam em clubes.
- **Simulação.** Uma simulação em cidades sintéticas, com o plano de tiles real,
  escolheu este estimador ([`pipeline.md`](pipeline.md) §8). O estimador por
  razão, o mais intuitivo, teve viés para cima nela, sobretudo na primeira
  versão, com correção rural agrupada. Essa simulação usou uma cidade mais densa
  que a real (~0,25 contra ~0,09 quadras por tile urbano) e sem efeito de clube,
  então a cobertura do IC no caso real, mais esparso, não foi verificada.

As outras duas colunas servem de comparação:

- **razão:** a contagem do modelo × (verdadeiras / preditas na auditoria), ou
  seja, a correção usual por precisão/recall;
- **expansão:** a média de quadras verdadeiras por tile da auditoria × o número
  de tiles, sem o modelo.

| Definição | Estimativa por diferença (principal) | IC 95 % | Razão | Expansão (sem modelo) |
|---|---|---|---|---|
| principal | **1.486** | 1.320–1.706 | 1.852 | 592 (269–1.023) |
| sem incertas | 1.432 | 1.297–1.616 | 1.684 | 538 (215–916) |
| estrita | 1.217 | 1.038–1.352 | 1.010 | 323 (54–646) |

**Por que a expansão dá tão pouco: o sorteio da auditoria saiu pobre em
quadras.**

- O modelo acha 8 quadras nos 300 tiles urbanos da auditoria. Pela taxa dele na
  cidade, o esperado seria cerca de 25 (1.347 × 300 / 16.147).
- Sortear 300 tiles urbanos com 8 detecções ou menos acontece cerca de 1 vez em
  100.
- O código de sorteio é um sorteio aleatório simples, então é azar, não erro.
- A expansão só enxerga a auditoria, então herda esse azar. O estimador por
  diferença usa a contagem do modelo em todos os tiles, então não herda. É
  justamente por isso que vale usar o modelo.
- A razão amplifica a proporção de 11 verdadeiras para 8 preditas da auditoria,
  então a distância dela para a estimativa por diferença é ruído de amostragem,
  não o viés medido na simulação (+5 %).

**Em que a correção se apoia.**

- Depois da revisão das discordâncias, só 3 dos 300 tiles urbanos da auditoria
  têm erro diferente de zero. Em cada um, o modelo perdeu uma quadra (+1);
  nenhum tile urbano tem falso positivo.
- Por isso o limite inferior do IC (≈1.347 no urbano) é a contagem bruta, sem
  correção.
- Uma quadra num tile urbano da auditoria vale cerca de 54 quadras na cidade
  (16.147 / 300). É por isso que uma única decisão de rótulo muda a estimativa
  em ~50.
- Nenhum tile da auditoria tem mais de 2 detecções, então o erro do modelo
  dentro de clubes, onde estão 46 % das detecções, não é medido, e o IC não o
  inclui.

**Por estrato (principal).**

- **Urbano:** 1.508 (1.347–1.724).
- **Rural com edificações:** −22 (−82 a 15). A única detecção desse estrato é
  um falso positivo de futsal que caiu justamente num tile da auditoria, então o
  número é ruído em torno de zero. O estimador por diferença não é truncado em
  zero, para continuar sem viés; truncando, daria 1.508.
- **Rural vazio:** 0. Há 0 detecções nos 522 tiles sorteados e 0 quadras nos 30
  tiles da auditoria. Esse estrato não acrescenta incerteza ao IC do total.

**Avaliação do modelo escolhido na auditoria** (limiar 0,70; centros nos
núcleos): 8 verdadeiros positivos, 1 falso positivo e 3 perdidas (2
poliesportivas e 1 incerta).

- Com a regra do dev (incertas ignoradas): precisão 0,89, recall 0,80.
- Contando a incerta: recall 0,73.

O estimador por diferença não usa essas taxas. O bootstrap leva o ruído dos
erros por tile para o IC.

### Checagem independente: precisão das detecções contadas

200 detecções sorteadas entre as 1.348 foram revistas uma a uma
(`check_detections.py`): **185 tênis, 14 poliesportivas, 1 incerta, 0 falsas,
0 duplicadas**. Precisão 1,00 (IC de Wilson 95 % 0,98–1,00); 0,925 na definição
estrita.

- **Limite inferior.** Não precisa de recall nenhum: pelo menos 0,98 × 1.348 ≈
  **1.320 quadras reais** estão entre as detecções. É a evidência mais forte que
  não depende da auditoria.
- **Total.** Dividir por um recall dá o total, mas o resultado depende de qual
  recall:
  - com o recall do dev (0,939, otimista, ver seção 4): 1.435;
  - com o recall da auditoria (0,73, muito ruidoso): ~1.850.

  A estimativa principal (1.486) fica dentro dessa faixa.
- **Diferença em relação ao dev e à auditoria.** A checagem não acha falsos
  positivos, enquanto o dev (11 de 119) e a auditoria (1 de 9) acham. A revisão
  não foi cega (a caixa aparecia), então pode ter sido branda. Alguns "falsos
  positivos" do dev também podem ser quadras que o rotulador perdeu; eles não
  foram reexaminados.

### Revisão da auditoria (declarada)

Depois da rodada na cidade, as 6 discordâncias entre modelo e rótulos na
auditoria foram reexaminadas nas imagens de 2017 + 2020 e salvas numa pasta nova
(`labels_adjudicated`; a primeira versão, `labels_reviewed`, foi mantida):

- 2 "falsos positivos" no tile 1230_27639 eram quadras de tênis reais que o
  rotulador perdeu (linhas de saque e T visíveis em 2020) → adicionadas;
- 1 quadra rotulada como poliesportiva (1239_27615) era de badminton (a linha
  central começa a ~2 m da rede, não na rede) → removida;
- 2 poliesportivas confirmadas (T de tênis sobre quadra de basquete) e o falso
  positivo de futsal confirmado.

| Rótulos da auditoria | P / R na auditoria (principal) | Estimativa (principal) | IC 95 % |
|---|---|---|---|
| revisados (antes da revisão das discordâncias) | 0,67 / 0,60 | 1.432 | 1.124–1.724 |
| **após a revisão (o reportado)** | 0,89 / 0,73 | **1.486** | 1.320–1.706 |

**Por que as duas versões são reportadas.**

- Revisar só as discordâncias favorece o modelo: erros que o modelo e o
  rotulador compartilham nunca são reexaminados.
- As três mudanças favoreceram o modelo.
- O limite inferior mais alto (1.124 → 1.320) vem inteiro dos 2 falsos
  positivos urbanos que a revisão removeu.
- Por isso o intervalo de antes da revisão, **1.124–1.724**, é a faixa
  conservadora. As duas estimativas pontuais diferem só em 54, uma quadra num
  tile urbano da auditoria.

## 7. Limitações

- **Data das imagens.** A contagem é de 2017. Quadras construídas ou removidas
  depois não aparecem; rodar em imagens mais novas exige só o download e a
  inferência.
- **Quadras cobertas** ficam de fora pela definição e são invisíveis por
  construção.
- **Auditoria pequena e pobre em quadras.**
  - 11 quadras avaliadas e só 3 tiles com erro sustentam toda a correção.
  - O IC é de −11 %/+15 % e provavelmente estreito demais: o bootstrap não
    consegue mostrar uma variação que 3 eventos não contêm.
  - Nenhum tile de clube foi sorteado, então os erros entre quadras vizinhas não
    são medidos.
- **Erro do rotulador.** Quadras que o modelo e o rotulador perderam não são
  corrigidas (a primeira passada da auditoria perdeu 10). Por isso, a estimativa
  provavelmente está baixa.
- **Revisão depois de ver os resultados** (seção 6): na dúvida, cite a faixa
  conservadora.
- **O dev é otimista** (seleção feita nele, enriquecido com o OSM, 15 % das
  quadras dele vistas no treino); os números do dev servem só para comparar
  modelos.
- **Ambiguidade das poliesportivas.** A diferença entre a principal (1.486) e a
  estrita (1.217) é uma questão de definição, não erro do modelo; a 0,3 m as
  linhas de tênis de uma poliesportiva estão no limite da visibilidade.
- **Um só rotulador.** Todos os rótulos e checagens foram feitos por uma pessoa;
  a re-rotulagem cega de 10 % da auditoria (concordância entre rotuladores),
  planejada, não foi feita. A checagem de precisão não foi cega.
- **Núcleo do tile de um lado só.**
  - O núcleo de cada tile é a parte de baixo à esquerda, então a margem de 40 m
    só existe à direita e em cima. Uma quadra perto da borda esquerda ou de
    baixo de um núcleo aparece cortada no tile que a conta.
  - Isso nunca causa contagem dupla, mas pode custar recall. A auditoria corrige
    o efeito na contagem, mas não o ruído que ele acrescenta.
  - Uma margem de 20 m em todos os lados evitaria isso.
- **Prédios altos** aparecem inclinados e fazem sombras longas no levantamento
  de 2017, o que pode esconder quadras em áreas densas de prédios; essas perdas
  só são corrigidas na medida em que a auditoria as contém.
- **Estratos rurais** são estimados por amostra. A incerteza rural não entra no
  IC do total, e a conferência humana do estrato de mata é de só 30 tiles.

## 8. Próximos passos

1. **Aumentar a auditoria, estratificada pela contagem do modelo.** Acrescentar
   tiles sorteados entre os grupos "0 detecções", "1–2" e "3 ou mais", com pesos
   no estimador. Isso põe clubes na auditoria e é o jeito mais barato de
   estreitar o IC e torná-lo honesto.
2. Rotulagem dupla e cega de parte da auditoria, para medir o erro do rotulador.
3. **Divisão espacial.** Refazer treino/dev com uma margem, tirando do treino os
   vizinhos dos tiles de dev e auditoria, e medir o dev de novo.
4. **Núcleo simétrico** (margem de 20 m em todos os lados) e uma nova rodada na
   cidade.
5. Sensibilidade ao limiar: reportar a estimativa em 0,5 e 0,6. A simulação
   deveria ser refeita no regime real (esparso, agrupado, recall menor em
   clubes).
6. Rodar no levantamento de 2020 (ou mais novo) para uma contagem atual, e medir
   a mudança 2017 → 2020 nos tiles da auditoria.
7. Testes do modelo: cabeça nova contra a cabeça do DOTA reaproveitada; entrada
   de 1536 px para quadras pequenas ou apagadas.
8. Contagem por subprefeitura (precisa dos polígonos das subprefeituras do
   GeoSampa).

## 9. Reprodutibilidade e evidências

Todo número acima vem de um arquivo do repositório ou de um comando
documentado: veja o guia de demonstração do [README](../../README.pt.md).
Sementes fixas: plano de tiles 42, conjuntos de auditoria e dev 2017, conjunto
de treino 2018, treino 0, bootstrap 0, amostra da checagem de precisão 0.
