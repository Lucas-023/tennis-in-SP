# Guia de Anotação: Quadras de Tênis Descobertas em São Paulo

> Versão em português de [`../annotation_guidelines.md`](../annotation_guidelines.md).
> Em caso de divergência, vale a versão em inglês (a da entrega).

Estas regras definem **o que conta como uma quadra de tênis descoberta** neste
projeto. Elas valem para toda anotação manual (conjunto de auditoria, de
desenvolvimento e rótulos de ajuste fino), para que duas pessoas aplicando as
regras ao mesmo tile cheguem à mesma contagem, e para que o número final
responda a uma pergunta bem definida.

Todos os exemplos são recortes da **ortofoto 2017 do GeoSampa**
(`Orto_PMD_RGB_2017`) a **0,3 m/pixel**, exatamente a imagem e a resolução que o
modelo e o anotador veem. Cada recorte cobre cerca de 100 m × 100 m.

---

## 1. Princípios

1. **Decidível só pela imagem.** Nenhuma regra pode depender de algo que a
   ortofoto não mostra (a quadra é usada? é pública? de quem é?).
2. **Fiel à pergunta.** "Quadra de tênis descoberta" = uma área de jogo
   desenhada para tênis, sem cobertura.
3. **Reprodutível.** Na dúvida, a regra diz o que fazer (conta, não conta, ou
   marca como incerta), em vez de deixar ao gosto de cada um.

## 2. Definição

> **Uma quadra** = uma área de jogo **marcada para tênis**, **descoberta** e
> **reconhecível como quadra de tênis na imagem**.

A unidade é a área de jogo, não o local: um clube com 12 quadras conta 12.

## 3. Tabela de decisão

| Caso | Conta? | Observação |
|---|---|---|
| Quadra exclusiva de tênis, qualquer piso (saibro, rápida, grama sintética) | **Sim** | Caso central |
| Várias quadras lado a lado na mesma área | **Sim, cada uma = 1** | Conta áreas de jogo, não blocos |
| Quadra na cobertura de prédio, descoberta | **Sim** | O local não importa |
| Quadra residencial particular | **Sim** | O dono não importa |
| Poliesportiva com **linhas de tênis visíveis**: a linha central de saque saindo da rede (o T com a linha de saque) ou os corredores de duplas | **Sim, marcar `multiuso`** | Reportada com e sem |
| Poliesportiva **sem** linhas de tênis visíveis (só círculo central, garrafões) | **Não** | Só basquete / futsal |
| Quadra de badminton (a linha central começa a ~2 m da rede, não nela) | **Não** | Outro esporte; fácil de confundir com o T |
| Quadra de vôlei (linhas de ataque a ~3 m da linha central) | **Não** | Outro esporte |
| Desgastada / abandonada, ainda reconhecível como tênis | **Sim** | "Existe", não "está em uso" |
| Não reconhecível mais (sem linhas, mato, piso refeito) | **Não** | |
| Parcialmente escondida por árvore ou sombra, com certeza | **Sim** | Caixa na quadra inteira |
| Parcialmente escondida, com dúvida | **Sim, marcar `uncertain`** | Reportada com e sem |
| Coberta por telhado, ginásio, lona, cobertura translúcida ou balão | **Não** | Exclusão pedida pelo desafio |
| Padel (20 × 10 m, paredes de vidro) | **Não** | Outro esporte |
| Beach tennis (areia, sem linhas fixas) | **Não** | Outro esporte |
| Pickleball / mini-tênis (≈ 13 × 6 m) | **Não** | Outro esporte / tamanho |
| Paredão, área sem linhas, quadra em construção sem linhas | **Não** | Ainda não é quadra |
| Quadra com o centro fora do município | **Não** | Mesma regra do pipeline |

## 4. Como desenhar a caixa

- **Caixa orientada (OBB)** sobre as **linhas externas da área de jogo**: linhas
  de fundo e laterais de duplas, ≈ 23,8 m × 11,0 m (≈ 79 × 37 px a 0,3 m).
  **Não** inclua a área de escape nem o alambrado.
  *Por quê:* o tamanho da caixa fica padronizado (≈ 261 m²), e é como o DOTA
  rotula quadras de tênis. (Um filtro geométrico de área e proporção foi
  planejado com base nisso, mas não aplicado.)
- **Quadras escondidas:** desenhe a caixa sobre a quadra **inteira**, deduzindo
  a parte escondida pelas linhas visíveis e pelo tamanho padrão.
- **Quadras vizinhas:** uma caixa por área de jogo; podem encostar, sem se
  sobrepor.
- **Os tiles se sobrepõem 40 m.** Anote toda quadra visível no tile, inclusive
  as cortadas pela borda se mais da metade aparece. A contagem dupla é removida
  depois pela regra do *núcleo* (a quadra só conta no tile cujo núcleo contém o
  centro dela), não pelo anotador.
- **Rótulos.** O formato YOLO-OBB não tem atributos, então as duas marcações
  viram nomes de rótulo (ids em `classes.txt`):

  | id | rótulo | significado |
  |---|---|---|
  | 0 | `tennis_court` | caso normal |
  | 1 | `tennis_court_multiuso` | poliesportiva com linhas de tênis visíveis (T ou corredores de duplas) |
  | 2 | `tennis_court_uncertain` | identidade duvidosa (oclusão, linhas apagadas) |

  No treino as três viram uma classe só; na avaliação e na estimativa final
  ficam separadas, para reportar o total com e sem 1 e 2.
- Padel, basquete, piscinas etc. **não** são rotulados: são negativos.
- **Data de referência:** 2017 (a imagem). As imagens de 2020 a 10 cm servem só
  para decidir quadras duvidosas; uma quadra construída depois de 2017 não
  conta. A mudança 2017 → 2020 não foi medida.

## 5. Exemplos

### Contam

| | |
|---|---|
| ![](../img/annotation/count_dedicated_hard.jpg) | **Quadras rápidas dedicadas.** Cada área azul dentro do entorno verde é uma quadra: conta 3. |
| ![](../img/annotation/count_adjacent_clay.jpg) | **Saibro lado a lado.** Um bloco, várias quadras: cada área de jogo (separada pelas linhas e postes de rede) conta 1. |
| ![](../img/annotation/count_rooftop.jpg) | **Quadras na cobertura.** Duas quadras verdes em cima de um prédio, descobertas: contam as duas. |
| ![](../img/annotation/count_residential.jpg) | **Quadra residencial.** Quadra particular no jardim de uma casa conta como qualquer outra. |
| ![](../img/annotation/degraded_counts.jpg) | **Desgastada, ainda reconhecível.** A quadra vermelha/verde desbotada à direita do campo de futebol ainda mostra as linhas: conta. |
| ![](../img/annotation/occluded_shadow.jpg) | **Sombra de torre.** Parte da quadra está na sombra, mas não há dúvida de que é quadra: conta, com a caixa na quadra inteira. |
| ![](../img/annotation/occluded_trees.jpg) | **Pouco contraste entre árvores.** Quadra verde escura num jardim, linhas fracas e bordas perto das copas: conta. Difícil para o detector, fácil para uma pessoa. |

### Não contam / pedem cuidado

| | |
|---|---|
| ![](../img/annotation/covered_hall.jpg) | **Galpão coberto.** O que estiver sob o telhado (aqui, quadras de padel segundo o OpenStreetMap) é invisível e coberto: não conta. |
| ![](../img/annotation/shadow_and_roof.jpg) | **Telhado ao lado das quadras.** As quadras de saibro (direita) contam; o telhado cinza (esquerda) pode cobrir quadras, mas quadras cobertas estão excluídas por definição. |
| ![](../img/annotation/tennis_vs_basketball.jpg) | **Tênis × basquete.** As duas quadras azuis são de tênis (contam); a verde com círculo central é poliesportiva/basquete sem desenho de tênis (não conta). |
| ![](../img/annotation/multiuso.jpg) | **Poliesportivas.** As duas quadras verdes (embaixo, à esquerda) têm garrafões de basquete. Só contam se as linhas de tênis estiverem visíveis (o T ou os corredores de duplas), como `multiuso`. A 0,3 m as linhas de tênis aqui não se distinguem: confira nas imagens de 2020 a 10 cm; se continuarem invisíveis, não conte. As de saibro acima contam normalmente. |
| ![](../img/annotation/degraded_not_recognizable.jpg) | **Não reconhecível.** O OpenStreetMap ainda marca uma quadra de tênis aqui, mas a imagem só mostra concreto com marcas fracas: não conta. |
| ![](../img/annotation/osm_no_court.jpg) | **Erro / desatualização do OpenStreetMap.** Marcado como quadra, mas nenhuma quadra aparece: não conta. O OSM é rótulo fraco, nunca verdade. |
| ![](../img/annotation/temporal_beach_2017.jpg) | **Construído depois de 2017.** Hoje o OSM mostra quadras de beach tennis aqui; em 2017 era terreno vazio. Anote o que a imagem de 2017 mostra (nada). |

## 6. Controle de qualidade

- Anote o **conjunto de auditoria** (tiles sorteados) **antes** de rodar
  qualquer modelo nele, e nunca o use para ajustar limiares.
- Todo tile da auditoria é revisado por inteiro: tile vazio é uma resposta
  explícita de "zero quadras", registrada como tal.
- Quadras duvidosas são decididas nas imagens de 2020 a 10 cm (tecla `t` no
  `annotate.py`); a auditoria inteira foi revisada assim.
- Planejada, mas **não feita**: uma segunda passada em 10 % dos tiles da
  auditoria (de preferência por outra pessoa) para medir a concordância.
