# Dossiê Completo do Projeto — Contexto para Redação do Artigo (Humanos e IA)

> **Como usar este arquivo:** se você (ou seu grupo) for utilizar uma Inteligência Artificial (Gemini, ChatGPT, Claude, etc.) para auxiliar na redação do artigo científico ou dos slides, **anexe ou cole este arquivo inteiro** na conversa. Ele concentra 100% dos fatos verificados, números exatos, decisões metodológicas, arquivos de código e limites científicos do projeto — evitando invenções ou distorções de métricas.

---

## 1. Identificação do Trabalho e Referência Original

* **Equipe:** Thales Gabriel Soares Amorim, Wandson Emanuel e Matheus Gabriel Vila Nova.
* **Artigo replicado:** Luís Gomes, António Branco, João Silva, João Rodrigues, Rodrigo Santos. *Open Sentence Embeddings for Portuguese with the Serafim PT\* encoders family*. `arXiv:2407.19527v1`, 2024 (*PORTULAN CLARIN*, Universidade de Lisboa).
* **Repositório dos modelos oficiais:** `PORTULAN/serafim-{100m,335m,900m}-portuguese-pt-sentence-encoder` e `PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir` (Hugging Face).
* **Escopo alcançado pelo nosso trabalho (duas fases):**
  1. **Fase 1 — Auditoria de Inferência dos Checkpoints Oficiais:** reprodução independente de `11/15` células da Tabela 3 do artigo (`100M`: 5/5 bases; `335M`: 5/5 bases; `900M`: 1/5 base — `ASSIN2`), com **coincidência exata nas 4 casas decimais publicadas** em todas as 11 avaliações (`projeto.ipynb`).
  2. **Fase 2 — Replicação do Pipeline Completo de Treinamento no Porte 100M (`Estágios 1 → 2 → 3 → 4`):** treinamento próprio (*full fine-tuning*) a partir do `neuralmind/bert-base-portuguese-cased` em GPU doméstica (RTX 3050 6 GB), replicando os 4 estágios metodológicos do artigo e comparando com o Serafim 100M oficial em **STS** (5 bases) e **IR** (`mMARCO-PT dev.small`, 50.000 passagens).

---

## 2. Arquitetura, Hardware e Engenharia de Eficiência

* **Modelo base:** `neuralmind/bert-base-portuguese-cased` (BERTimbau Base, *mean pooling*, `max_seq_length=128`).
* **Porte exato treinado:** **108.923.136 parâmetros** (100% treináveis — *full fine-tuning*, sem congelamento de camadas e sem LoRA), embeddings de **768 dimensões** — idêntico ao porte 100M do Serafim oficial.
* **Hardware utilizado:** Notebook Windows com **NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)** e **8 GB RAM** (`7,69 GB` utilizáveis).
* **Ambiente:** Python `3.13.3`, PyTorch `2.11.0+cu128`, CUDA `12.8`, `sentence-transformers==6.2.0`, `transformers==5.21.0`, `accelerate==1.16.0`, `datasets==5.1.0` (`requirements/treino-cuda.txt`).
* **Soluções de engenharia que viabilizaram os 4 estágios em 6 GB VRAM + 8 GB RAM:**
  1. **Precisão mista (`fp16=True`)** e `dataloader_num_workers=0` / `dataloader_pin_memory=False` (evita estouro de RAM no Windows).
  2. **`CachedGISTEmbedLoss` (*Gradient Cache*):** matematicamente equivalente à `GISTEmbedLoss` do artigo, permitiu treinar com **lotes grandes** (`batch_size=64` no Estágio 2 com `mini_batch_size=8` → pico de `2,68 GiB` VRAM; `batch_size=128` no Estágio 4 com `mini_batch_size=16` → pico de `3,08 GiB` VRAM), garantindo forte sinal de negativos *in-batch* (`BatchSamplers.NO_DUPLICATES`).
  3. **Leitura em *streaming* de corpora massivos:** OPUS (`Helsinki-NLP/opus-100`), PLUE (`dlb/plue` `MNLI/SNLI`) e `unicamp-dl/mmarco` (`portuguese_collection.tsv` com `8.841.736` passagens / `3,27 GB`) processados em duas passadas em *streaming* com `< 300 MB` de RAM.
  4. **Modelo guia (*interim model*):** no Estágio 2 usamos nosso próprio checkpoint do Estágio 3 isolado (`0,8090` STS) como guia congelado; no Estágio 4 usamos nosso checkpoint `1→2→3` (`0,8097` STS) como base e guia congelado — reproduzindo fielmente o `train-config.yaml` oficial de `PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir` (com `must_retokenize=False`, mesmo tokenizador).

---

## 3. Mapa Resumido do Código Desenvolvido

* `src/serafim/treino_utils.py`: utilidades compartilhadas (cache local HF, carregamento de checkpoints encadeados, normalização das 5 bases STS, avaliação Spearman e exportação automática de JSON/CSV).
* `scripts/treinar_estagio1_ct.py`: Estágio 1 — `ContrastiveTensionLossInBatchNegatives` em streaming sobre `Helsinki-NLP/opus-100` (`en-pt`).
* `scripts/treinar_estagio2_nli.py`: Estágio 2 — `CachedGISTEmbedLoss` sobre triplas `(anchor, positive, negative)` extraídas de `dlb/plue` (`MNLI` + `SNLI`).
* `scripts/treinar_estagio3_sts.py`: Estágio 3 — `CoSENTLoss` (também suporta `AnglELoss` e `CosineSimilarityLoss`) nas 5 bases STS combinadas (`18.916` pares de treino, `3.556` pares de validação).
* `scripts/treinar_estagio4_ir.py`: Estágio 4 — `CachedGISTEmbedLoss` em pares `(query, positive)` do `unicamp-dl/mmarco` PT, validado com `InformationRetrievalEvaluator` em `dev.small` (`6.980` queries × `50.000` passagens).
* `scripts/avaliar_ir_mmarco.py`: benchmark IR comparativo padronizado no mesmo corpus determinístico de `50.000` passagens (`BERTimbau Cru`, `Nosso 1→2→3`, `Nosso 1→2→3→4`, `Serafim 100M IR Oficial`).
* `destaques_vs_serafim100m/`: resumo e CSV dos cenários em que superamos o Serafim 100M original.

---

## 4. Comparação de Escala de Dados e Passos (Nosso Modelo vs. Serafim 100M Oficial)

Ambos os modelos têm exatamente **108,9M parâmetros**, diferindo no volume de dados/passos nos estágios massivos:

| Estágio | Serafim 100M Oficial (Artigo / `train-config.yaml`) | Nossa Replicação (RTX 3050 6 GB) | Proporção | Duração | Pico VRAM |
| :--- | :--- | :--- | :---: | ---: | ---: |
| **1 — CT (OPUS PT)** | ~6,73M sentenças × 1 ép. | **80.000** sentenças × 1 ép. (`5.000` passos, `bs=16`) | ~1,2% | 22,58 min | 4.721 MiB |
| **2 — NLI (PLUE)** | ~534k triplas × 10 ép. (~5,34M ex.) | **80.000** triplas × 2 ép. (`2.500` passos, `bs=64`) | ~3,0% | 114,04 min | 2.741 MiB |
| **3 — STS (5 bases)** | 100% (18,9k pares) × 20 ép. | **100%** (`18.916` pares) × 16 ép. (`9.472` passos, `bs=32`) | 100% dados / 80% ép. | 47,67 min | 3.034 MiB |
| **4 — IR (mMARCO)** | ~40M–80M pares × 1 ép. (`361.643` passos, `bs=220`) | **120.000** pares × 2 ép. (`1.876` passos, `bs=128`) | ~0,5% passos | 125,36 min | 3.155 MiB |

*(Tempo total do pipeline completo `1 → 2 → 3 → 4`: **~5h10 min** em uma GPU doméstica de 6 GB.)*

---

## 5. Resultados Consolidados (Números Exatos Verificados)

### 5.1. Similaridade Textual Semântica — STS (Correlação de Spearman, cosseno)

| Base de Teste | Var. | Pares | BERTimbau Cru | Exp. 1 (Só Est. 3, 20 ép.) | Est. 1 (CT) | Est. 1→2 (NLI) | **Est. 1→2→3 (`CoSENT`)** | **Est. 1→2→3→4 (IR)** | Serafim 100M Oficial |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ASSIN2** | PT-BR | 2.448 | 0,6145 | 0,8114 | 0,6542 | 0,7873 | **0,8162** | 0,8053 | 0,8214 |
| **ASSIN PT-BR** | PT-BR | 2.000 | 0,6442 | 0,7867 | 0,6801 | 0,7624 | **0,7896** | **0,7899** | 0,7871 |
| **ASSIN PT-PT** | PT-PT | 2.000 | 0,5968 | 0,8049 | 0,6846 | 0,7841 | **0,8035** | 0,7951 | 0,8119 |
| **STSb-PT** | PT-PT | 1.379 | 0,5388 | 0,8227 | 0,6880 | 0,8068 | **0,8241** | 0,8218 | 0,8350 |
| **IRIS-STS** | PT-PT | 556 | 0,6869 | 0,8190 | 0,7498 | 0,7794 | **0,8149** | 0,8122 | 0,8290 |
| **Média (5)** | — | 8.383 | 0,6162 | 0,8090 | **0,6913** | **0,7840** | **0,8097** | **0,8049** | 0,8169 |

### 5.2. Recuperação de Informação — IR (`mMARCO-PT dev.small`, 6.980 queries × 50.000 passagens)

| Modelo Avaliado | MRR@10 | NDCG@10 | Recall@10 | MAP@100 | Accuracy@1 | Ganho MRR@10 vs. Base |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BERTimbau 100M Cru** | 0,1649 | 0,1891 | 0,2779 | 0,1647 | 0,1160 | — |
| **Nosso Estágios `1 → 2 → 3` (STS)** | 0,2894 | 0,3212 | 0,4386 | 0,2907 | 0,2232 | +0,1245 |
| **Nosso Estágios `1 → 2 → 3 → 4` (IR)** *(1.876 passos)* | **0,5948** | **0,6282** | **0,7475** | **0,5939** | **0,5189** | **+0,4299** |
| **Serafim 100M IR Oficial** *(361.643 passos)* | 0,7912 | 0,8170 | 0,9086 | 0,7882 | 0,7294 | +0,6263 |

*Curva do nosso Estágio 4:* Step 0 (`0,2894`) → Step 450 (`0,5482`) → Step 900 (`0,5746`) → Step 1.350 (`0,5919`) → Step 1.800 (`0,5941`) → Step 1.876 (**`0,5949`**).

---

## 6. Principais Achados e Destaques para Discussão no Artigo

1. **Superação absoluta no `ASSIN PT-BR`:** nosso modelo superou o Serafim 100M oficial (`0,7871`) tanto após o Estágio 3 (`0,7896`, **`+0,0025`**) quanto após o Estágio 4 (`0,7899`, **`+0,0028`**), impulsionado pelo Estágio 2 com triplas NLI em PT-BR (`PLUE`).
2. **Ganho incremental comprovado em todos os 4 estágios:**
   * Estágio 1 (CT, 0 rótulos): `+0,0751` em STS (`0,6162 → 0,6913`, com `+0,1492` no STSb-PT).
   * Estágio 2 (NLI / `CachedGISTEmbedLoss`): `+0,0927` em STS *zero-shot* (`0,6913 → 0,7840`, atingindo `0,8068` no STSb-PT antes de ver qualquer par STS).
   * Estágio 3 (`CoSENTLoss`): eleva para `0,8097` (a apenas `-0,0072` do Serafim 100M oficial) com convergência bem mais rápida que o Estágio 3 isolado (época 1 já abre em `0,8612` na validação vs. `0,8330` no Exp. 1; pico `0,8774` na época 13).
   * Estágio 4 (IR / mMARCO): **mais que dobra** o `MRR@10` (`0,2894 → 0,5948`, **`+0,3054`**) e eleva `Recall@10` de `43,9%` para `74,8%`, demonstrando por que modelos treinados apenas em STS não bastam para busca densa assimétrica.
3. **Eficiência por passo no Estágio 4:** no marco equivalente de ~1.800 passos, nosso modelo atingiu **`MRR@10 = 0,5949`** (step 1.876) contra `0,5461` registrado no CSV oficial dos autores (step 1.809).
4. **Preservação do espaço semântico STS via modelo guia:** o uso do modelo `1→2→3` como guia congelado evitou esquecimento catastrófico em STS após o Estágio 4 (`0,8097 → 0,8049`, queda de apenas `-0,0048`).
5. **Limitações honestas a reportar no artigo (não omitir):**
   * Recortes reduzidos nos Estágios 1, 2 e 4 por restrição de hardware local (6 GB VRAM / 8 GB RAM), explicando o gap de `-0,0072` na média STS e de `-0,1964` em `MRR@10` final no IR.
   * No Estágio 2, o uso do PLUE (PT-BR geral) beneficiou `ASSIN2` e `ASSIN PT-BR`, mas reduziu levemente `IRIS-STS` (domínio jurídico PT-PT: `0,8190 → 0,8149`) frente ao Estágio 3 isolado.
   * A avaliação IR foi feita no `mMARCO-PT dev.small` com corpus determinístico de `50.000` passagens (alinhado ao `validation_ir_corpus_size=50000` do `train-config.yaml` dos autores, mas distinto do teste TREC DL 2019 traduzido sobre 8,8M passagens da Tabela 4 do artigo).

---

## 7. Prompt Sugerido para o Grupo Usar com IA na Redação do Artigo

```text
Você é um coautor especialista em Processamento de Linguagem Natural (PLN).
Use EXCLUSIVAMENTE os dados, tabelas, arquitetura, scripts e limitações documentados
no arquivo anexo (DOSSIE_ARTIGO_IA.md) para me ajudar a redigir a seção [SEÇÃO DESEJADA:
ex. Metodologia / Resultados / Discussão] do nosso artigo científico de replicação do
Serafim PT* (Gomes et al., 2024, arXiv:2407.19527).

Regras obrigatórias:
1. Não invente nenhuma métrica, dataset ou hiperparâmetro fora do dossiê.
2. Mantenha tom acadêmico objetivo em português (padrão SBC/IEEE).
3. Cite corretamente os autores originais do Serafim PT* e explique com clareza a
   diferença entre o porte do modelo (108,9M parâmetros idênticos) e a escala de dados/passos.
4. Destaque de forma honesta tanto os ganhos (incluindo a superação no ASSIN PT-BR e
   a eficiência por passo no Estágio 4) quanto as limitações de hardware.
```
