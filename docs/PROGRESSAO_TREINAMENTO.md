# Progressão dos Experimentos de Treinamento — Replicação do Serafim 100M

Registro progressivo dos experimentos de **treinamento próprio** para replicação metodológica do artigo *Open Sentence Embeddings for Portuguese with the Serafim PT* encoders family* (Gomes et al., arXiv:2407.19527v1), organizado como base de evidências para o relatório científico e apresentação.

> **Diferença de escopo em relação à Fase 1 (Avaliação):** na Fase 1 do projeto foram avaliados os *checkpoints* finais já publicados pelos autores (`PORTULAN/serafim-*`), validando o pipeline de métricas em 11 combinações STS (coincidência nas 4 casas decimais). Esta documentação registra a **Fase 2**: o treinamento efetivo a partir do encoder base (`100M` de parâmetros) utilizando os métodos propostos no artigo.

---

## 1. Visão Geral da Estratégia de Replicação (Porte 100M)

* **Encoder base escolhido:** `neuralmind/bert-base-portuguese-cased` (BERTimbau Base, ~100M parâmetros, arquitetura BERT com dimensão 768 — mesma arquitetura de base do Serafim 100M).
* **Hardware local utilizado:** Notebook Windows com **NVIDIA GeForce RTX 3050 6GB Laptop GPU** e **8 GB RAM** (`7,7 GB` utilizáveis).
* **Ambiente de software:** Python `3.13.3`, PyTorch `2.11.0+cu128`, CUDA `12.8`, `sentence-transformers==6.2.0`, `transformers==5.21.0`, `accelerate==1.16.0`, `datasets==5.1.0` (registrado em `requirements/treino-cuda.txt`).

---

## 2. Experimento 1 — Estágio 3 Isolado: Fine-tuning STS com `CoSENTLoss`

* **Data de execução:** 05/12/2026
* **Script:** `scripts/treinar_estagio3_sts.py`
* **Objetivo:** Avaliar o impacto isolado do Estágio 3 do artigo (ajuste fino supervisionado nos 5 datasets STS combinados usando `CoSENTLoss`), partindo diretamente do BERTimbau Base 100M sem os estágios prévios 1 (CT) e 2 (NLI/GISTEmbed).

### 2.1. Configuração Experimental e Dados

* **Dados de treino combinados (18.923 pares normalizados para `[0, 1]`):**
  * `nilc-nlp/assin2` (train: 6.500 | val: 500 | test: 2.448) — escala `1–5`
  * `nilc-nlp/assin` (`ptbr`) (train: 2.500 | val: 500 | test: 2.000) — escala `1–5`
  * `nilc-nlp/assin` (`ptpt`) (train: 2.500 | val: 500 | test: 2.000) — escala `1–5`
  * `PhilipMay/stsb_multi_mt` (`pt`) (train: 5.749 | dev: 1.500 | test: 1.379) — escala `0–5`
  * `stjiris/IRIS_sts` (train: 1.674 | val: 556 | test: 556) — escala `0–5`
* **Hiperparâmetros e restrições de hardware:**
  * Pooling: `mean pooling`, `max_seq_length = 128`
  * Função de perda: `CoSENTLoss`
  * Épocas: `20` (`11.840` passos totais; seleção automática do melhor checkpoint por Spearman na validação combinada)
  * Lote efetivo: `32` (`per_device_train_batch_size=16`, `gradient_accumulation_steps=2`)
  * Taxa de aprendizado: `2e-5`, `warmup_ratio=0.1`, `fp16=True`, `seed=42`
  * Proteção de RAM: `dataloader_num_workers=0`, `dataloader_pin_memory=False`
* **Custo real observado:**
  * Duração total: **57,04 min** (`3.422,27 s`)
  * Pico de VRAM alocada: **3.033,6 MiB** (~50% dos 6 GB da RTX 3050)
  * Temperatura observada durante o treino: ~80 °C (~63 W)
  * Melhor checkpoint selecionado: **Época 16** (`checkpoint-9472`, Spearman de validação combinada = **0,8770**, Pearson = **0,8741**).

### 2.2. Resultados Comparativos nos Conjuntos de Teste (Spearman)

Valores detalhados também exportados em [`resultados/treino_estagio3_cosent_resumo.csv`](../resultados/treino_estagio3_cosent_resumo.csv) e [`modelos/estagio3_sts_cosent/resumo_avaliacao.json`](../modelos/estagio3_sts_cosent/resumo_avaliacao.json).

| Base de Teste | Variante | Pares | BERTimbau 100M Cru (Tab. 3) | **Nosso Estágio 3 (`CoSENT`)** | Serafim 100M Oficial (Est. 1+2+3) | Ganho vs. Base | Diferença vs. Serafim 100M |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ASSIN2** | PT-BR | 2.448 | 0,6145 | **0,8114** | 0,8214 | +0,1969 | -0,0100 |
| **ASSIN PT-BR** | PT-BR | 2.000 | 0,6442 | **0,7867** | 0,7871 | +0,1425 | **-0,0004** |
| **ASSIN PT-PT** | PT-PT | 2.000 | 0,5968 | **0,8049** | 0,8119 | +0,2081 | -0,0070 |
| **STSb em português** | PT-PT | 1.379 | 0,5388 | **0,8227** | 0,8350 | +0,2839 | -0,0123 |
| **IRIS-STS** | PT-PT | 556 | 0,6869 | **0,8190** | 0,8290 | +0,1321 | -0,0100 |
| **Média simples (5 bases)** | — | 8.383 | 0,6162 | **0,8090** | 0,8169 | **+0,1927** | **-0,0079** |

### 2.3. Curva de Convergência na Validação Combinada

Dados completos em [`resultados/treino_estagio3_cosent_epocas.csv`](../resultados/treino_estagio3_cosent_epocas.csv).

| Época | Eval Loss | Spearman (Val. Combinada) | Pearson (Val. Combinada) | Observação |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 5,771 | 0,8330 | 0,8245 | Grande salto inicial |
| 2 | 5,815 | 0,8540 | 0,8495 | +0,0210 |
| 3 | 5,842 | 0,8641 | 0,8585 | +0,0101 |
| 5 | 6,570 | 0,8717 | 0,8668 | Cruzou 0,87 |
| 8 | 7,307 | 0,8741 | 0,8686 | Ganho contínuo |
| 12 | 8,145 | 0,8759 | 0,8727 | Aproximação do platô |
| **16** | **8,750** | **0,8770** | **0,8741** | **Melhor checkpoint selecionado** |
| 20 | 9,145 | 0,8755 | 0,8737 | Leve queda após o pico |

### 2.4. Pontos-Chave para o Artigo e Apresentação

1. **Validação da tese central de fine-tuning:** o ajuste fino supervisionado com `CoSENTLoss` elevou a média de Spearman de **0,6162 → 0,8090** (**+19,3 pontos percentuais**), confirmando a afirmação do artigo de que encoders fundacionais exigem fine-tuning dedicado para tarefas de sentence embedding.
2. **Superioridade sobre modelos multilíngues e ingleses:** mesmo com apenas 100M de parâmetros e rodando somente o Estágio 3 em uma GPU doméstica de 6 GB, nosso modelo superou com folga todos os baselines multilíngues/ingleses da Tabela 3 do artigo (ex.: `distiluse-135m-multilingual`, que pontua entre `0,6982` e `0,7687`).
3. **Quantificação empírica do ganho dos Estágios 1 e 2:** a distância média de apenas **`-0,0079`** em relação ao Serafim 100M oficial (chegando a apenas `-0,0004` no ASSIN PT-BR) mostra que o Estágio 3 captura a maior parte do desempenho em STS, enquanto os Estágios 1 (Contrastive Tension) e 2 (NLI com GISTEmbed) respondem pelo refinamento final de ~0,008 a 0,012 pontos.
4. **Comportamento da `CoSENTLoss` ao longo das 20 épocas:** a `eval_loss` cresceu de `5,771` para `8,750` enquanto o **Spearman** subiu continuamente até a época 16 (`0,8770`). Por ser uma perda baseada em ordenação relativa de pares (*ranking loss*), o modelo continua refinando a ordem das similaridades mesmo quando a magnitude da penalidade nos casos mais difíceis aumenta — justificando tecnicamente o critério dos autores de selecionar o checkpoint pela métrica de Spearman na validação, e não pela menor loss.

---

## 3. Experimento 2 — Pipeline Sequencial Completo (`Estágio 1 → Estágio 2 → Estágio 3`)

* **Data de execução:** 05/12/2026
* **Scripts:** `scripts/treinar_estagio1_ct.py` → `scripts/treinar_estagio2_nli.py` → `scripts/treinar_estagio3_sts.py` (com utilidades compartilhadas em `src/serafim/treino_utils.py`).
* **Objetivo:** Replicar a sequência completa de treinamento STS do artigo (*CT não supervisionado → GISTEmbed em NLI → CoSENT em STS*) a partir do `neuralmind/bert-base-portuguese-cased` (100M) na RTX 3050 de 6 GB, medindo o ganho incremental de cada estágio e avaliando quanto nos aproximamos do Serafim 100M oficial (`0,8169`).

### 3.1. Configuração e Custo por Estágio

| Etapa | Dados / Recorte | Função de Perda | Hiperparâmetros Principais | Duração | Pico VRAM | Melhor Val. STS (Spearman) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **Estágio 1 (CT)** | `Helsinki-NLP/opus-100` (`en-pt`, streaming): **80.000** sentenças PT únicas | `ContrastiveTensionLossInBatchNegatives` | 1 época (`5.000` passos), `batch=16`, `lr=5e-5`, `fp16=True` | **22,58 min** | **4.721,3 MiB** | `0,7473` (step 5.000) |
| **Estágio 2 (NLI)** | `dlb/plue` (`MNLI` + `SNLI` PT-BR): **80.000** triplas (de 457.836 geradas) | `CachedGISTEmbedLoss` (GradCache, guia = Exp. 1 congelado) | 2 épocas (`2.500` passos), `batch=64` (`mini_batch=8`), `NO_DUPLICATES`, `lr=2e-5` | **114,04 min** | **2.741,0 MiB** | `0,8366` (step 2.500) |
| **Estágio 3 (STS)** | 5 bases STS combinadas (`18.916` pares treino) | `CoSENTLoss` | 16 épocas (`9.472` passos), `batch=16×2`, `lr=2e-5`, `fp16=True` | **47,67 min** | **3.033,6 MiB** | **`0,8774`** (época 13) |

> **Destaque técnico (`CachedGISTEmbedLoss`):** o uso de *Gradient Cache* (`mini_batch_size=8`) permitiu treinar o Estágio 2 com **`batch_size=64`** (64 negativos por lote) usando apenas **`2,68 GiB`** de VRAM — menos da metade dos 6 GB da RTX 3050. Além disso, o uso do checkpoint do Exp. 1 (`estagio3_sts_cosent/melhor_modelo`) como modelo guia congelado reproduziu o conceito de *"small interim model"* do artigo com `must_retokenize=False` (mesmo tokenizador BERTimbau).

### 3.2. Evolução Etapa por Etapa nos Conjuntos de Teste STS (Spearman)

Arquivos CSV exportados: [`treino_estagio1_ct_resumo.csv`](../resultados/treino_estagio1_ct_resumo.csv), [`treino_estagio2_nli_gist_resumo.csv`](../resultados/treino_estagio2_nli_gist_resumo.csv) e [`treino_estagio123_cosent_resumo.csv`](../resultados/treino_estagio123_cosent_resumo.csv).

| Base de Teste | Variante | BERTimbau Cru | **Estágio 1 (CT)** | **Estágios 1→2 (NLI)** | **Estágios 1→2→3 (`CoSENT`)** | Exp. 1 (Só Est. 3) | Serafim 100M Oficial | Diff `1→2→3` vs. Oficial |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ASSIN2** | PT-BR | 0,6145 | 0,6542 | 0,7873 | **0,8162** | 0,8114 | 0,8214 | -0,0052 |
| **ASSIN PT-BR** | PT-BR | 0,6442 | 0,6801 | 0,7624 | **0,7896** | 0,7867 | 0,7871 | **+0,0025** |
| **ASSIN PT-PT** | PT-PT | 0,5968 | 0,6846 | 0,7841 | **0,8035** | 0,8049 | 0,8119 | -0,0084 |
| **STSb em português** | PT-PT | 0,5388 | 0,6880 | 0,8068 | **0,8241** | 0,8227 | 0,8350 | -0,0109 |
| **IRIS-STS** | PT-PT | 0,6869 | 0,7498 | 0,7794 | **0,8149** | 0,8190 | 0,8290 | -0,0141 |
| **Média simples (5)** | — | 0,6162 | **0,6913** | **0,7840** | **0,8097** | 0,8090 | 0,8169 | **-0,0072** |

### 3.3. Principais Achados Científicos do Pipeline `1 → 2 → 3`

1. **Contribuição progressiva clara de cada estágio:**
   * **Estágio 1 (CT — 100% não supervisionado):** elevou a média STS de `0,6162 → 0,6913` (**`+0,0751`**), com salto de `+0,1492` no STSb-PT sem ver nenhum exemplo rotulado.
   * **Estágio 2 (NLI — `CachedGISTEmbedLoss`):** elevou a média de `0,6913 → 0,7840` (**`+0,0927`** adicionais, atingindo `0,8068` no STSb-PT em *zero-shot* para STS).
   * **Estágio 3 (`CoSENTLoss`, 16 épocas):** convergiu muito mais rápido que o Exp. 1 (já abriu a época 1 em `0,8612` na validação vs. `0,8330` do Exp. 1; atingiu novo recorde de validação **`0,8774`** na época 13) e elevou a média final para **`0,8097`**.
2. **Superação do Serafim 100M oficial no ASSIN PT-BR e ganho expressivo em PT-BR:**
   * Comparado ao Exp. 1 (só Estágio 3), o pipeline `1 → 2 → 3` melhorou **ASSIN2** (`0,8114 → 0,8162`, `+0,0048`, cortando o gap até o artigo pela metade), **ASSIN PT-BR** (`0,7867 → 0,7896`, **`+0,0025` acima do Serafim 100M oficial!**) e **STSb-PT** (`0,8227 → 0,8241`, `+0,0014`).
3. **Efeito de variante/domínio explicado pelos dados do Estágio 2:**
   * Enquanto as bases PT-BR e gerais ganharam desempenho, **IRIS-STS** (domínio jurídico em PT-PT) e **ASSIN PT-PT** recuaram ligeiramente (`-0,0041` e `-0,0014` frente ao Exp. 1). Isso é coerente com o fato de o Estágio 2 ter sido treinado em triplas NLI do **PLUE** (traduzidas para PT-BR de domínio geral) e com recortes locais (`80k` sentenças OPUS vs. `6,73M` no artigo, e `80k` triplas × 2 épocas vs. `534k` × 10 épocas no artigo).
4. **Eficiência computacional notável:**
   * Com apenas **~1,2% do volume de dados do Estágio 1** e **~3% do volume de passos do Estágio 2** do artigo, rodando integralmente em uma RTX 3050 de 6 GB em ~3 horas totais, o modelo atingiu **`0,8097`** (a apenas `-0,0072` do Serafim 100M oficial).

---

## 4. Experimento 3 — Estágio 4: Especialização em Recuperação de Informação (IR / mMARCO PT)

* **Data de execução:** 05/12/2026
* **Scripts:** `scripts/treinar_estagio4_ir.py` e `scripts/avaliar_ir_mmarco.py`.
* **Objetivo:** Replicar o Estágio 4 do artigo (seguindo a receita oficial publicada em `PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir/train-config.yaml`) partindo do nosso checkpoint `1 → 2 → 3` (`modelos/estagio123_sts_cosent/melhor_modelo`), medindo tanto o ganho em Recuperação de Informação (`MRR@10`, `NDCG@10`, `Recall@10`) quanto a preservação de desempenho em STS.

### 4.1. Configuração Experimental e Engenharia de Memória

* **Base e Modelo Guia:** ambos inicializados em `modelos/estagio123_sts_cosent/melhor_modelo` (guia congelado com `must_retokenize=False`, reproduzindo exatamente o `train-config.yaml` dos autores).
* **Dados de treino (`unicamp-dl/mmarco` PT):** **120.000 pares** únicos `(query, positive)` extraídos em duas passadas em *streaming* de `portuguese_collection.tsv` (`8.841.736` linhas, `3,27 GB`) + `triples.train.ids.small.tsv` + `portuguese_queries.train.tsv` (< 300 MB de RAM durante a varredura; cache compacto salvo em `.cache/mmarco_pt_cache/`).
* **Loss e hiperparâmetros:** `CachedGISTEmbedLoss` (`batch_size=128`, `mini_batch_size=16`, `BatchSamplers.NO_DUPLICATES`), `lr=2e-5`, `weight_decay=0.01`, `warmup_steps=0.1`, `fp16=True`, `2` épocas (`1.876` passos).
* **Protocolo de validação IR (alinhado ao `train-config.yaml` oficial):** `InformationRetrievalEvaluator` em `portuguese_queries.dev.small.tsv` (**6.980 queries**) + `qrels.dev.small.tsv` (`7.433` passagens relevantes) sobre corpus determinístico de **50.000 passagens** (`validation_ir_corpus_size=50000`).
* **Custo real observado:** duração total **`125,36 min`**, pico de VRAM **`3.154,7 MiB`** (~51% da RTX 3050 de 6 GB).

### 4.2. Curva de Aprendizado IR no `mMARCO-PT dev.small` (50.000 passagens)

Dados completos em [`resultados/treino_estagio4_ir_mmarco_ir_epocas.csv`](../resultados/treino_estagio4_ir_mmarco_ir_epocas.csv).

| Passo | Época | MRR@10 | NDCG@10 | Recall@10 | Accuracy@1 | Accuracy@10 | Observação |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 *(Est. 1→2→3)* | 0,00 | 0,2894 | 0,3212 | 0,4386 | 0,2232 | — | Antes do Estágio 4 |
| 450 | 0,48 | 0,5482 | 0,5823 | 0,7053 | 0,4706 | 0,7148 | Grande salto inicial (+0,2588) |
| 900 | 0,96 | 0,5746 | 0,6092 | 0,7326 | 0,4966 | 0,7404 | Fim da época 1 |
| 1.350 | 1,44 | 0,5919 | 0,6253 | 0,7452 | 0,5150 | 0,7537 | Ganho contínuo |
| 1.800 | 1,92 | 0,5941 | 0,6274 | 0,7462 | 0,5179 | 0,7543 | Aproximação do platô |
| **1.876** | **2,00** | **0,5949** | **0,6283** | **0,7474** | **0,5191** | **0,7554** | **Melhor checkpoint selecionado** |

### 4.3. Benchmark Comparativo IR no Mesmo Corpus (`mMARCO-PT dev.small`, 50.000 passagens)

Resultados consolidados em [`resultados/comparacao_ir_mmarco_50k.csv`](../resultados/comparacao_ir_mmarco_50k.csv) e [`resultados/comparacao_ir_mmarco_50k.json`](../resultados/comparacao_ir_mmarco_50k.json).

| Modelo Avaliado | MRR@10 | NDCG@10 | Recall@10 | MAP@100 | Accuracy@1 | Ganho MRR@10 vs. Base |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BERTimbau 100M Cru** | 0,1649 | 0,1891 | 0,2779 | 0,1647 | 0,1160 | — |
| **Nosso Estágios 1→2→3 (STS)** | 0,2894 | 0,3212 | 0,4386 | 0,2907 | 0,2232 | +0,1245 |
| **Nosso Estágios 1→2→3→4 (IR)** *(120k pares, 1.876 passos)* | **0,5948** | **0,6282** | **0,7475** | **0,5939** | **0,5189** | **+0,4299** |
| **Serafim 100M IR Oficial** *(~40M pares, 361.643 passos)* | 0,7912 | 0,8170 | 0,9086 | 0,7882 | 0,7294 | +0,6263 |

### 4.4. Trade-off STS Pós-Estágio 4 (Preservação Semântica)

Resultados completos em [`resultados/treino_estagio4_ir_mmarco_resumo.csv`](../resultados/treino_estagio4_ir_mmarco_resumo.csv).

* **Média STS (5 bases):** `0,8097` (`1→2→3`) → **`0,8049`** (`1→2→3→4`) — queda mínima de apenas **`-0,0048`**:
  * `ASSIN2`: `0,8053` | `ASSIN PT-BR`: **`0,7899`** (**`+0,0028` acima do Serafim 100M STS oficial!**) | `ASSIN PT-PT`: `0,7951` | `STSb-PT`: `0,8218` | `IRIS-STS`: `0,8122`.

### 4.5. Achados Científicos do Estágio 4 para o Artigo e Apresentação

1. **Validação cruzada do protocolo IR:** no nosso corpus determinístico de 50.000 passagens (`dev.small`), o `Serafim 100M IR Oficial` atingiu `MRR@10 = 0,7912` (muito próximo ao `0,7793` registrado no CSV oficial de validação dos autores em 50.000 passagens), validando a fidelidade da nossa avaliação.
2. **Por que o Estágio 4 é indispensável para busca densa (IR):** mesmo após atingir `0,8097` em STS, o modelo `1→2→3` pontuou apenas `0,2894` em `MRR@10` (tarefa assimétrica *consulta curta → passagem longa*). O Estágio 4 **mais que dobrou** o desempenho (`0,2894 → 0,5948`, **`+30,5 pontos percentuais`** em MRR@10; `Recall@10` de `43,9% → 74,8%`) em ~2 horas na RTX 3050.
3. **Aderência à trajetória oficial por passo:** no CSV oficial dos autores (`eval/Information-Retrieval_evaluation_mmarco-pt-dev-small_results.csv`), o modelo oficial atingiu `MRR@10 = 0,5461` no passo `1.809` (`batch=220`) e `0,5887` no passo `3.618`. Nosso modelo atingiu **`0,5949`** em apenas `1.876` passos (`batch=128`) — demonstrando que o método replicado acompanha fielmente a curva original, e que a distância restante até `0,7912` decorre diretamente da escala de dados/passos (`120k` pares / `1.876` passos vs. `~40M` pares / `361.643` passos no artigo).
4. **Preservação do espaço semântico STS via modelo guia:** o uso do checkpoint do Estágio 3 como guia congelado na `CachedGISTEmbedLoss` evitou esquecimento catastrófico em STS (`0,8097 → 0,8049`, apenas `-0,0048`).

---

## 5. Quadro de Progressão Geral (Pipeline Completo de 4 Estágios)

| Experimento | Estágios Executados | Função de Perda | Média STS (5 bases) | MRR@10 IR (50k) | Status |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Baseline (Artigo Tab. 3) | Nenhum (BERTimbau 100M cru) | — | 0,6162 | 0,1649 | Referência |
| **Exp. 1** | **Estágio 3 isolado (20 ép.)** | **`CoSENTLoss`** | **0,8090** | — | **Concluído** |
| **Exp. 2a** | **Estágio 1 (80k OPUS, 1 ép.)** | **`ContrastiveTensionLossInBatchNegatives`** | **0,6913** | — | **Concluído** |
| **Exp. 2b** | **Estágios 1 → 2 (80k PLUE, 2 ép.)** | **`CT` → `CachedGISTEmbedLoss`** | **0,7840** | — | **Concluído** |
| **Exp. 2c** | **Estágios 1 → 2 → 3 (16 ép.)** | **`CT` → `CachedGISTEmbedLoss` → `CoSENTLoss`** | **0,8097** | **0,2894** | **Concluído** |
| **Exp. 3** | **Estágios 1 → 2 → 3 → 4 (120k mMARCO, 2 ép.)** | **`...` → `CachedGISTEmbedLoss (IR)`** | **0,8049** | **0,5948** | **Concluído** |
| Alvo STS (Artigo Tab. 3) | Estágios 1 → 2 → 3 (Serafim 100M oficial) | `CT` → `GISTEmbed` → `CoSENT` | 0,8169 | — | Referência |
| Alvo IR (Benchmark 50k) | Estágios 1 → 2 → 3 → 4 (Serafim 100M IR oficial) | `...` → `GISTEmbed (IR)` | — | 0,7912 | Referência |
