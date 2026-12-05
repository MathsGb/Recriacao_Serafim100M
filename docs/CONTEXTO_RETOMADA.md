# Contexto de Retomada do Projeto — Replicação Científica do Serafim PT*

> **Finalidade deste arquivo:** servir como resumo completo de contexto (*handoff*) para iniciar novas conversas com o assistente sem perder o histórico técnico, resultados já obtidos, restrições de hardware e decisões de arquitetura.
>
> **Última atualização:** 05/12/2026

---

## 1. Identificação e Objetivo Atual

* **Artigo replicado:** *Open Sentence Embeddings for Portuguese with the Serafim PT* encoders family* — Luís Gomes, António Branco, João Silva, João Rodrigues, Rodrigo Santos (`arXiv:2407.19527v1`, PDF em `pdf/`).
* **Equipe:** Thales Gabriel Soares Amorim, Wandson Emanuel e Matheus Gabriel Vila Nova.
* **Repositório base:** `Wuel1/mineracao-texto` (pasta local raiz do código: `M:\Desenvolvimento\mineracao-texto-homolog\mineracao-texto-homolog`).
* **Foco atual do desenvolvimento (Fase 2):** além da Fase 1 já feita pelo grupo (auditoria de inferência dos checkpoints oficiais publicados em `PORTULAN/serafim-*`), o objetivo atual é **replicar os 4 estágios de treinamento do artigo usando o porte de 100M de parâmetros** (base `neuralmind/bert-base-portuguese-cased`), comparando funções de perda e estágios e documentando a progressão para o artigo e apresentação.

---

## 2. Hardware e Ambiente Configurado (Pronto para Uso)

### Hardware local da máquina
* **GPU:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.144 MiB` VRAM, TGP 85 W, driver CUDA 13.5).
* **RAM do sistema:** **7,7 GB** (8 GB instalados; normalmente apenas `1,0–2,0 GB` livres com Windows + IDE abertos — **principal gargalo a respeitar nos scripts**).
* **Comportamento validado em treino real (Estágio 3, 20 épocas):** rodou estável por `57 min`, pico de VRAM `3.033 MiB` (~50%), temperatura ~80 °C (~63 W).

### Ambiente virtual Python já pronto
* **Caminho do executável:** `M:\Desenvolvimento\mineracao-texto-homolog\mineracao-texto-homolog\.venv\Scripts\python.exe`
* **Perfil registrado em:** `requirements/treino-cuda.txt` (herda `requirements/lock-cuda.txt` sem alterá-lo + `accelerate==1.16.0`).
* **Versões validadas:**
  * Python `3.13.3`
  * PyTorch `2.11.0+cu128` (`torch.cuda.is_available() == True`)
  * `sentence-transformers==6.2.0` (nota: importar losses/modules/evaluation via `sentence_transformers.sentence_transformer.*` para evitar *DeprecationWarning*)
  * `transformers==5.21.0`, `accelerate==1.16.0`, `datasets==5.1.0`
  * Todas as losses dos 4 estágios verificadas: `ContrastiveTensionLossInBatchNegatives`, `GISTEmbedLoss`, `MultipleNegativesRankingLoss`, `CoSENTLoss`, `AnglELoss`, `CosineSimilarityLoss`.
* **Cache HF:** scripts configuram `HF_HOME` e `HF_DATASETS_CACHE` dentro de `.cache/` da raiz do projeto.

### Travas de segurança obrigatórias nos scripts de treino (para 6 GB VRAM + 8 GB RAM)
* `fp16=True`
* `max_seq_length=128`
* `per_device_train_batch_size` conservador (`8` a `16`) + `gradient_accumulation_steps`
* `dataloader_num_workers=0` e `dataloader_pin_memory=False` (crucial no Windows com 8 GB de RAM)
* Carregamento em *streaming* ou recortes calibrados nos datasets grandes (OPUS, PLUE/NLI, mMARCO)
* `save_total_limit=1`, `gc.collect()` e `torch.cuda.empty_cache()` ao final

---

## 3. Estado Consolidado do Projeto

### Fase 1 — Avaliação dos checkpoints oficiais (já existente no repositório)
* **11/15 avaliações STS concluídas** com coincidência nas 4 casas decimais com a Tabela 3 do artigo:
  * `Serafim 100M`: 5/5 bases (`ASSIN2`, `ASSIN PT-BR`, `ASSIN PT-PT`, `STSb-PT`, `IRIS-STS`).
  * `Serafim 335M`: 5/5 bases.
  * `Serafim 900M`: 1/5 bases (`ASSIN2`).
* **Observação técnica:** ao rodar `scripts/validar_resultados.py` nesta máquina Windows, as métricas/hashes canônicos passam, mas o hash bruto em bytes de `referencia_autores.csv` falha (provavelmente conversão `LF`/`CRLF` ao copiar os arquivos). Não alteramos os arquivos originais da Fase 1.

### Fase 2 — Replicação dos métodos de treinamento (100M)
* **Scripts criados e validados (todos os 4 estágios + benchmark IR):**
  * `src/serafim/treino_utils.py` (carregamento seguro de checkpoints encadeados, avaliação STS e exportação automática de JSON/CSVs).
  * `scripts/treinar_estagio1_ct.py` (`ContrastiveTensionLossInBatchNegatives` em streaming de `Helsinki-NLP/opus-100`).
  * `scripts/treinar_estagio2_nli.py` (`CachedGISTEmbedLoss` com GradCache sobre triplas de `dlb/plue` `MNLI` + `SNLI`, guiado pelo modelo do Exp. 1).
  * `scripts/treinar_estagio3_sts.py` (`CoSENTLoss` / `AnglELoss` / `CosineSimilarityLoss`, padrão 16 épocas, aceita `--base-model` encadeado).
  * `scripts/treinar_estagio4_ir.py` (`CachedGISTEmbedLoss` em pares do `unicamp-dl/mmarco` PT com streaming de 2 passadas e validação `InformationRetrievalEvaluator` em `dev.small` 50k passagens).
  * `scripts/avaliar_ir_mmarco.py` (benchmark IR padronizado em 50k passagens comparando `BERTimbau Cru`, `Nosso 1→2→3`, `Nosso 1→2→3→4` e `Serafim 100M IR Oficial`).
  * `.gitignore` atualizado com `modelos/`.
* **Experimento 1 concluído (`Estágio 3 isolado — CoSENTLoss, 20 épocas`):**
  * Média STS: **0,8090** (vs. `0,6162` base e `0,8169` Serafim 100M oficial; diff `-0,0079`). Checkpoint em `modelos/estagio3_sts_cosent/melhor_modelo`.
* **Experimento 2 concluído (`Pipeline Sequencial 1 → 2 → 3`):**
  * **Estágio 1 (CT — 80k sentenças OPUS PT, 1 época, 22,58 min, pico VRAM 4.721 MiB):** média STS **`0,6913`** (`+0,0751` sem rótulos).
  * **Estágio 2 (NLI — `CachedGISTEmbedLoss`, 80k triplas PLUE, 2 épocas, `batch=64`/`mini=8`, 114,04 min, pico VRAM 2.741 MiB):** média STS **`0,7840`** (`+0,0927` sobre Est. 1).
  * **Estágio 3 encadeado (`1 → 2 → 3`, `CoSENTLoss`, 16 épocas, 47,67 min, pico VRAM 3.034 MiB, melhor val. época 13 = `0,8774`):**
    * `ASSIN2`: **0,8162** | `ASSIN PT-BR`: **0,7896** (`+0,0025` acima do Serafim 100M oficial!) | `ASSIN PT-PT`: **0,8035** | `STSb-PT`: **0,8241** | `IRIS-STS`: **0,8149** | **Média:** **0,8097** (`-0,0072` vs. oficial).
* **Experimento 3 concluído (`Estágio 4 — IR / mMARCO PT, 120k pares × 2 épocas`):**
  * Base e guia congelado = checkpoint `1→2→3`, `CachedGISTEmbedLoss` (`batch=128`, `mini=16`, `lr=2e-5`, `125,36 min`, pico VRAM `3.155 MiB`).
  * **Benchmark IR (`mMARCO-PT dev.small`, 6.980 queries × 50.000 passagens):**
    * `BERTimbau 100M Cru`: `MRR@10 = 0,1649` (`NDCG@10 = 0,1891`, `Recall@10 = 0,2779`)
    * `Nosso 1→2→3 (STS)`: `MRR@10 = 0,2894` (`NDCG@10 = 0,3212`, `Recall@10 = 0,4386`)
    * **`Nosso 1→2→3→4 (IR)`**: **`MRR@10 = 0,5948`** (**`+0,3054` sobre Est. 3**, `NDCG@10 = 0,6282`, `Recall@10 = 0,7475`, `Acc@1 = 0,5189`)
    * `Serafim 100M IR Oficial`: `MRR@10 = 0,7912` (`NDCG@10 = 0,8170`, `Recall@10 = 0,9086`)
  * **STS pós-Estágio 4:** média **`0,8049`** (queda mínima de `-0,0048`; `ASSIN PT-BR = 0,7899`).
* **Artefatos de documentação/progressão salvos:**
  * `docs/PROGRESSAO_TREINAMENTO.md`
  * `resultados/treino_estagio3_cosent_{resumo,epocas}.csv`
  * `resultados/treino_estagio1_ct_{resumo,epocas}.csv`
  * `resultados/treino_estagio2_nli_gist_{resumo,epocas}.csv`
  * `resultados/treino_estagio123_cosent_{resumo,epocas}.csv`
  * `resultados/treino_estagio4_ir_mmarco_{resumo,ir_epocas}.csv`
  * `resultados/comparacao_ir_mmarco_50k.{csv,json}`

---

## 4. Decisões para Planejar na Próxima Conversa

O usuário deseja **planejar e analisar antes de executar a próxima etapa**. Os caminhos principais a decidir são:

1. **Estudo de ablação das perdas no Estágio 3 (Seção 3 do artigo):**
   * Rodar `--loss angle` (`AnglELoss`) e `--loss cosine` (`CosineSimilarityLoss`) com o mesmo script `scripts/treinar_estagio3_sts.py` para comprovar a afirmação do artigo de que CoSENT e AnglE são muito próximos entre si e superam significativamente a `CosineSimilarityLoss` clássica do SBERT.
   * Avaliar se usamos `early stopping` ou ~12–16 épocas (já que o pico do CoSENT foi na época 16 e já chegou a 0,875+ na época 10–12).
2. **Construção do pipeline sequencial dos 4 estágios (`1 → 2 → 3 → 4`):**
   * **Estágio 1 (CT — `ContrastiveTensionLossInBatchNegatives`):** definir fonte/recorte de sentenças do OPUS em português (ex.: TED 2020 + Tatoeba, 50k–100k sentenças) e travas de VRAM (CT usa 2 instâncias do modelo 100M na GPU).
   * **Estágio 2 (NLI — `GISTEmbedLoss` com modelo guia):** construir triplas `(anchor, positive, negative)` a partir do PLUE (MNLI + SNLI em PT-BR), escolher modelo guia leve (ex.: nosso próprio modelo do Estágio 3 recém-treinado, exatamente como os autores fizeram com um "small interim model"!), e definir tamanho de amostra/épocas viáveis em 6 GB VRAM.
   * **Estágio 3 encadeado:** aplicar `CoSENTLoss` sobre o checkpoint vindo de `1 → 2` e medir se fechamos a diferença de `-0,0079` até o Serafim 100M oficial (`0,8169`).
   * **Estágio 4 (IR — `GISTEmbedLoss` no mMARCO):** definir recorte viável via *streaming* e estratégia de avaliação `MRR@10`.
3. **Organização para o artigo/apresentação:**
   * Gerar gráficos comparativos (ex.: curva de épocas do CoSENT, barras Base vs. Cosine vs. CoSENT vs. AnglE vs. 1+2+3 vs. Serafim 100M).
   * Definir se os estágios mais pesados (1, 2 e 4) rodam localmente na RTX 3050 ou se os scripts também ficam prontos para Google Colab (T4 15 GB).

---

## 5. Como Iniciar a Nova Conversa

Na próxima conversa, basta enviar algo como:
> *"Leia `mineracao-texto-homolog/docs/CONTEXTO_RETOMADA.md` e `mineracao-texto-homolog/docs/PROGRESSAO_TREINAMENTO.md`. Quero planejar e analisar com cuidado qual deve ser a nossa próxima etapa de experimentos."*
