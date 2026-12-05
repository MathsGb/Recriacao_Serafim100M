# Reprodução do Serafim PT*

Trabalho de Mineração de Texto para reproduzir a avaliação e o pipeline de treinamento de **Open Sentence Embeddings for Portuguese with the Serafim PT* encoders family**, de **Luís Gomes, António Branco, João Silva, João Rodrigues e Rodrigo Santos** (*PORTULAN CLARIN*).  
[Artigo no arXiv (`arXiv:2407.19527`)](https://arxiv.org/abs/2407.19527) · [Coleção Serafim no Hugging Face](https://huggingface.co/PORTULAN) · [PDF de referência](pdf/)

**O que fazemos neste repositório:**
1. **Fase 1 (Avaliação dos checkpoints publicados):** auditamos os encoders oficiais (`100M`, `335M`, `900M`) nas mesmas bases e métricas do artigo em [projeto.ipynb](projeto.ipynb) (`11/15` células STS concluídas com coincidência nas 4 casas decimais).
2. **Fase 2 (Replicação dos 4 estágios de treinamento no porte 100M):** implementamos e executamos o pipeline sequencial completo **`1 → 2 → 3 → 4`** (`CT` → `NLI/GISTEmbed` → `STS/CoSENT` → `IR/GISTEmbed`) a partir do `neuralmind/bert-base-portuguese-cased` em GPU doméstica (RTX 3050 6 GB).
   * Veja o resumo completo dos experimentos em **[docs/PROGRESSAO_TREINAMENTO.md](docs/PROGRESSAO_TREINAMENTO.md)**.
   * Veja os pontos específicos onde nossa replicação superou o Serafim 100M original em **[destaques_vs_serafim100m/](destaques_vs_serafim100m/)**.

## Fluxo de treinamento do artigo

```mermaid
flowchart TD
    subgraph AUTORES["Treinamento descrito no artigo"]
        B["Encoder base pré-treinado: Albertina ou BERTimbau"] --> CT["1. Texto OPUS em português · CT · 1 época"]
        CT --> NLI["2. Triplas NLI · GISTEmbed + modelo guia · 10 épocas"]
        NLI --> D["3. Conjuntos de treino STS combinados"]
        D --> C["CoSENT · 20 épocas"]
        D --> A["AnglE · 20 épocas"]
        C --> V["Selecionar alternativa e checkpoint pela validação"]
        A --> V
        V --> S["Checkpoint final Serafim STS"]
        S --> IR["4. Triplas mMARCO · GISTEmbed · 1 época"]
        IR --> R["Checkpoint final Serafim IR"]
    end
    subgraph LOCAL["Reprodução atual deste grupo"]
        P["Carregar pesos STS já publicados"] --> E["Avaliar separadamente os conjuntos de teste"]
        E --> M["Calcular Spearman e comparar com o artigo"]
    end
    S -. "Pesos prontos; sem refazer treinamento" .-> P
```

| Etapa dos autores | Dados / objetivo | Épocas descritas no artigo | Situação neste projeto |
| --- | --- | --- | --- |
| 1 — CT | Texto português sem rótulos (OPUS) | 1 | **Reproduzido (100M)** em recorte de 80k sentenças (`treinar_estagio1_ct.py`) |
| 2 — GISTEmbed | NLI (PLUE MNLI+SNLI) em triplas + modelo guia | 10 | **Reproduzido (100M)** com `CachedGISTEmbedLoss` em 80k triplas × 2 ép. (`treinar_estagio2_nli.py`) |
| 3 — CoSENT ou AnglE | 5 bases STS combinadas; seleção pela validação | 20 por alternativa | **Reproduzido (100M)** com `CoSENTLoss` isolado (20 ép.) e encadeado `1→2→3` (16 ép.) (`treinar_estagio3_sts.py`) |
| 4 — GISTEmbed IR | Pares/triplas do mMARCO PT | 1 | **Reproduzido (100M)** com `CachedGISTEmbedLoss` em 120k pares × 2 ép. + benchmark `MRR@10` 50k (`treinar_estagio4_ir.py`, `avaliar_ir_mmarco.py`) |
| Avaliação dos pesos oficiais | Mesmo checkpoint publicado em testes separados | Sem treinamento | 11/15 avaliações STS concluídas (`projeto.ipynb`) |

CoSENT e AnglE são **alternativas**, não dois treinamentos consecutivos. O fluxo é aplicado aos encoders de cada tamanho; não se treina o 100M para transformá-lo em 335M ou 900M. A tabela também está na [célula 1 do notebook](projeto.ipynb#cell-id=metodologia-e-fluxo), para visualizadores sem suporte a Mermaid.

## Onde estamos

Estado consolidado em **26/10/2026**: **11 avaliações STS concluídas**, todas coincidentes com os valores do artigo nas quatro casas decimais publicadas.

<!-- RESULTADOS:INICIO -->
| Modelo | Base | Artigo | Reprodução local | Célula |
| --- | --- | ---: | --- | --- |
| Serafim 100M | ASSIN2 | 0,8214 | [0,8213710864](projeto.ipynb#cell-id=resultado-100m-assin2) | 6 (código) |
| Serafim 100M | ASSIN PT-BR | 0,7871 | [0,7870871976](projeto.ipynb#cell-id=resultado-100m-assin-ptbr) | 8 (código) |
| Serafim 100M | ASSIN PT-PT | 0,8119 | [0,8118871090](projeto.ipynb#cell-id=resultado-100m-assin-ptpt) | 10 (código) |
| Serafim 100M | STSb em português | 0,8350 | [0,8350121026](projeto.ipynb#cell-id=resultado-100m-stsb-pt) | 12 (código) |
| Serafim 100M | IRIS-STS | 0,8290 | [0,8290070035](projeto.ipynb#cell-id=resultado-100m-iris-sts) | 14 (código) |
| Serafim 335M | ASSIN2 | 0,8323 | [0,8323470719](projeto.ipynb#cell-id=resultado-335m-assin2) | 20 (código) |
| Serafim 335M | ASSIN PT-BR | 0,7978 | [0,7977719320](projeto.ipynb#cell-id=resultado-335m-assin-ptbr) | 22 (código) |
| Serafim 335M | ASSIN PT-PT | 0,8210 | [0,8210186771](projeto.ipynb#cell-id=resultado-335m-assin-ptpt) | 24 (código) |
| Serafim 335M | STSb em português | 0,8486 | [0,8485613711](projeto.ipynb#cell-id=resultado-335m-stsb-pt) | 26 (código) |
| Serafim 335M | IRIS-STS | 0,8226 | [0,8225747364](projeto.ipynb#cell-id=resultado-335m-iris-sts) | 28 (código) |
| Serafim 900M | ASSIN2 | 0,8267 | [0,8266516662](projeto.ipynb#cell-id=resultado-900m-assin2) | 33 (código) |
| Serafim 900M | ASSIN PT-BR | 0,7883 | Pendente | [Resumo: 35](projeto.ipynb#cell-id=resumo-900m) |
| Serafim 900M | ASSIN PT-PT | 0,8307 | Pendente | [Resumo: 35](projeto.ipynb#cell-id=resumo-900m) |
| Serafim 900M | STSb em português | 0,8570 | Pendente | [Resumo: 35](projeto.ipynb#cell-id=resumo-900m) |
| Serafim 900M | IRIS-STS | 0,8231 | Pendente | [Resumo: 35](projeto.ipynb#cell-id=resumo-900m) |
<!-- RESULTADOS:FIM -->

Os números são **Spearman**, não acurácia. A concordância em quatro casas não significa igualdade de todas as predições dos autores. Valores completos, referências e diferenças estão em [resultados/resumo_sts.csv](resultados/resumo_sts.csv) e nos arquivos `comparacao.csv` de cada execução.

**Navegação:** cada valor reproduzido é um link para o ID da célula que exibe sua saída. O JupyterLab tem [suporte experimental a esses links](https://jupyterlab.readthedocs.io/en/stable/user/urls.html#linking-notebook-sections); em outros visualizadores o link pode abrir apenas o arquivo. A coluna **Célula** fornece a posição absoluta, começando em 1 e contando Markdown e código, não o contador `In[N]`. O [mapa detalhado de resultados](docs/RESULTADOS.md) fornece também o ID pesquisável e o CSV de cada avaliação. Pendências apontam ao resumo, sem simular resultados locais.

| Parte do artigo | Progresso |
| --- | --- |
| STS do Serafim 100M (pesos oficiais) | 5/5 bases |
| STS do Serafim 335M (pesos oficiais) | 5/5 bases |
| STS do Serafim 900M (pesos oficiais) | 1/5 bases |
| **Replicação do treinamento 100M (Estágios `1 → 2 → 3 → 4`)** | **Concluída** ([PROGRESSAO_TREINAMENTO.md](docs/PROGRESSAO_TREINAMENTO.md)) |
| **Benchmark comparativo IR (`mMARCO-PT dev.small`, 50k passagens)** | **Concluído** ([comparacao_ir_mmarco_50k.csv](resultados/comparacao_ir_mmarco_50k.csv)) |
| **Pontos onde superamos o Serafim 100M original** | **Documentado em [destaques_vs_serafim100m/](destaques_vs_serafim100m/)** |

### Resumo dos Resultados da Fase 2 (Treinamento Próprio 100M)

| Etapa Executada | Média STS (5 bases, Spearman) | ASSIN PT-BR (Spearman) | mMARCO-PT 50k (`MRR@10`) |
| :--- | ---: | ---: | ---: |
| BERTimbau 100M Cru *(Baseline)* | 0,6162 | 0,6442 | 0,1649 |
| Estágio 3 Isolado (`CoSENT`, 20 ép.) | 0,8090 | 0,7867 | — |
| Estágio 1 (`CT`, 80k OPUS) | 0,6913 | 0,6801 | — |
| Estágios `1 → 2` (`CachedGISTEmbed`, 80k PLUE) | 0,7840 | 0,7624 | — |
| **Estágios `1 → 2 → 3` (`CoSENT`, 16 ép.)** | **0,8097** | **0,7896** *(+0,0025 vs. oficial)* | 0,2894 |
| **Estágios `1 → 2 → 3 → 4` (`IR`, 120k mMARCO)** | **0,8049** | **0,7899** *(+0,0028 vs. oficial)* | **0,5948** |
| Serafim 100M Oficial *(Referência dos autores)* | 0,8169 | 0,7871 | 0,7912 *(variante IR)* |

### Reproduzir o Pipeline de Treinamento (GPU CUDA — 6 GB VRAM)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/treino-cuda.txt

# Estágio 1 — Contrastive Tension (OPUS PT em streaming)
.\.venv\Scripts\python.exe scripts/treinar_estagio1_ct.py --max-sentences 80000 --epochs 1

# Estágio 2 — NLI com CachedGISTEmbedLoss (PLUE MNLI+SNLI)
.\.venv\Scripts\python.exe scripts/treinar_estagio2_nli.py --max-triplets 80000 --epochs 2

# Estágio 3 — Fine-tuning STS encadeado (CoSENTLoss, 16 épocas)
.\.venv\Scripts\python.exe scripts/treinar_estagio3_sts.py --base-model modelos/estagio2_nli_gist/melhor_modelo --loss cosent --epochs 16 --run-tag estagio123_cosent --output-dir modelos/estagio123_sts_cosent

# Estágio 4 — Especialização IR no mMARCO PT + Benchmark comparativo (50k passagens)
.\.venv\Scripts\python.exe scripts/treinar_estagio4_ir.py --max-pairs 120000 --epochs 2 --batch-size 128 --mini-batch-size 16 --lr 2e-5
.\.venv\Scripts\python.exe scripts/avaliar_ir_mmarco.py --dev-corpus-size 50000
```

## Começar pelo modo de consulta

Para os integrantes que querem entender o projeto e conferir os resultados, **não é necessário ter GPU, instalar CUDA ou baixar modelos**.

Os comandos abaixo são para PowerShell, executados na raiz deste repositório. O ambiente original usa **Python 3.14.6**; recomendamos Python 3.14 para seguir os arquivos de versões utilizados.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/consulta.txt
.\.venv\Scripts\python.exe scripts/validar_resultados.py
.\.venv\Scripts\python.exe scripts/executar_notebook.py --somente-resultados
```

O primeiro comando de validação confere os 11 resultados STS e o controle em CPU: revisões, contagens, IDs, hashes dos dados, Spearman recalculado e referência dos autores. O segundo preenche o notebook com os resultados existentes, sem carregar encoders ou realizar nova inferência.

**Ao abrir o notebook no VS Code:** selecione o interpretador `.venv/Scripts/python.exe` no seletor de kernel. O padrão do notebook é `SOMENTE_RESULTADOS = True`. Execute todas as células para visualizar as tabelas e gráficos.

O modo de consulta regrava as saídas do notebook e os resumos, mas preserva os arquivos originais de cada execução. Ele exige que as pastas `config/revisoes/` e `resultados/` tenham sido recebidas junto com o código.

## Fazer uma nova avaliação na GPU

Use o perfil completo CUDA, em vez do perfil de consulta, para repetir a configuração de bibliotecas da execução original. O arquivo foi validado em Windows com a RTX 3050 de 6 GB e inclui o índice oficial do PyTorch CUDA 12.8.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/lock-cuda.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
.\.venv\Scripts\python.exe scripts/executar_notebook.py --experiment 900m-assin2 --device cuda
```

O teste de disponibilidade deve imprimir `True` antes de executar com `--device cuda`. O código falha explicitamente se CUDA for solicitado e não estiver disponível. Apenas os modelos com novas avaliações selecionadas são carregados; os demais resultados são lidos dos arquivos existentes.

Exemplos de seleção:

```powershell
# Repetir apenas o 100M no ASSIN2.
.\.venv\Scripts\python.exe scripts/executar_notebook.py --experiment assin2 --device cuda

# Repetir duas bases do 335M.
.\.venv\Scripts\python.exe scripts/executar_notebook.py --experiment 335m-assin-ptbr 335m-assin-ptpt --device cuda

# Repetir todas as 11 combinações implementadas.
.\.venv\Scripts\python.exe scripts/executar_notebook.py --experiment all --device cuda
```

| Modelo | Nomes aceitos em `--experiment` |
| --- | --- |
| 100M | `assin2`, `assin-ptbr`, `assin-ptpt`, `stsb-pt`, `iris-sts` |
| 335M | `335m-assin2`, `335m-assin-ptbr`, `335m-assin-ptpt`, `335m-stsb-pt`, `335m-iris-sts` |
| 900M | Apenas `900m-assin2` nesta etapa |
| Todos os implementados | `all`, usado sozinho |

**Uma nova inferência sobrescreve os artefatos da combinação selecionada de modelo, base e dispositivo.** Para guardar duas rodadas, preserve a pasta da execução anterior antes de repetir. Uma rodada de consulta não deve ser apresentada como uma nova avaliação dos modelos.

Para instalar o ambiente CPU, executar sem GPU, trabalhar em outros terminais ou resolver problemas comuns, veja [docs/EXECUCAO.md](docs/EXECUCAO.md).

## Como o projeto está organizado

```text
Artigo/
├── README.md                    # Entrada do projeto para o grupo
├── projeto.ipynb                 # Notebook único de análise e avaliações
├── config/revisoes/              # Commits fixados dos modelos e dos dados
├── docs/                        # Metodologia, execução, próximos passos e histórico
├── pdf/                         # Artigo utilizado como referência
├── requirements/                # Perfis de consulta, CPU e CUDA
├── resultados/                  # Evidências das execuções e resumos
├── scripts/                     # Comandos de execução, validação e geração do notebook
└── src/serafim/                  # Configurações, avaliação e comparação CPU/CUDA
```

| Local | Para que serve |
| --- | --- |
| [src/serafim/configuracoes.py](src/serafim/configuracoes.py) | IDs dos encoders, bases, referências do artigo, lotes e nomes das saídas |
| [src/serafim/avaliacao.py](src/serafim/avaliacao.py) | Inferência, métricas, exportação e conferência dos resultados |
| [src/serafim/caminhos.py](src/serafim/caminhos.py) | Caminhos do repositório, centralizados |
| [scripts/executar_notebook.py](scripts/executar_notebook.py) | Executa o notebook com o Python utilizado no comando |
| [scripts/validar_resultados.py](scripts/validar_resultados.py) | Confere os arquivos existentes sem modelos, downloads ou GPU |
| [scripts/gerar_notebook.py](scripts/gerar_notebook.py) | Recria a estrutura do notebook sem saídas; uso de manutenção |
| [scripts/atualizar_documentacao.py](scripts/atualizar_documentacao.py) | Atualiza a comparação artigo/reprodução e confere os links de células |
| [config/notebook_celulas.json](config/notebook_celulas.json) | Mapa dos IDs e posições absolutas das células de resultado |
| [config/revisoes/](config/revisoes/) | Revisões imutáveis para repetir os mesmos pesos e dados |
| [resultados/README.md](resultados/README.md) | Explica cada arquivo e pasta de resultados |

`.venv/`, `.cache/`, `__pycache__/` e checkpoints do Jupyter são arquivos locais ignorados pelo Git. O Explorer do VS Code os oculta por meio de `.vscode/settings.json`; eles continuam no disco. A `.cache/` contém os downloads do Hugging Face e arquivos temporários, não o código principal.

## Recursos e tempos já medidos

| Modelo / ASSIN2 | Lote | Inferência na RTX 3050 | Pico alocado pelo PyTorch |
| --- | ---: | ---: | ---: |
| 100M | 32 | 5,45 s | 465,11 MiB |
| 335M | 32 | 15,92 s | 1.340,08 MiB |
| 900M | 8 | 100,72 s | 3.530,38 MiB |

Tempos excluem download, carregamento e a segunda avaliação de conferência. Não são um benchmark controlado. O consumo total da GPU inclui sistema e outras aplicações; uma base com frases diferentes pode consumir outra quantidade de memória.

Os pesos dos três modelos somam aproximadamente **5,3 GB** de downloads, além de bibliotecas e cache. Por padrão, ficam na `.cache/` e não devem ser incluídos no repositório. Para consulta dos resultados, esses downloads não são necessários.

## Leitura e trabalho em grupo

- [Metodologia e limites da reprodução](docs/METODOLOGIA.md): dados, métricas, treinamento versus avaliação e limites das comparações.
- [Artigo × reprodução e localização no notebook](docs/RESULTADOS.md): valores publicados, diferenças, células e CSVs de cada resultado.
- [Execução detalhada](docs/EXECUCAO.md): instalação por perfil, comandos, kernel, CPU/GPU, arquivos alterados e problemas comuns.
- [Próximos passos](docs/PROXIMOS_PASSOS.md): pendências reais, ordem recomendada e critérios para concluir cada etapa.
- [Colaboração](docs/COLABORACAO.md): como dividir o trabalho, alterar código, registrar execuções e revisar resultados.
- [Estudo completo](docs/ESTUDO_REPLICACAO.md): histórico técnico, referências e detalhes das avaliações já realizadas.

Antes de compartilhar uma alteração, execute `scripts/validar_resultados.py` e atualize a documentação correspondente.

## Referência e Créditos aos Autores Originais (Serafim PT*)

Este projeto é uma replicação acadêmica independente baseada no trabalho original da equipe **PORTULAN CLARIN** (Universidade de Lisboa). Todo o mérito pela concepção da família de encoders **Serafim PT\***, pela metodologia de 4 estágios e pelos modelos oficiais publicados pertence aos autores originais:

* **Artigo:** Luís Gomes, António Branco, João Silva, João Rodrigues, Rodrigo Santos. *Open Sentence Embeddings for Portuguese with the Serafim PT\* encoders family*. arXiv:2407.19527, 2024. Disponível em: <https://arxiv.org/abs/2407.19527>
* **Modelos oficiais no Hugging Face:**
  * [`PORTULAN/serafim-100m-portuguese-pt-sentence-encoder`](https://huggingface.co/PORTULAN/serafim-100m-portuguese-pt-sentence-encoder)
  * [`PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir`](https://huggingface.co/PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir)
  * [`PORTULAN/serafim-335m-portuguese-pt-sentence-encoder`](https://huggingface.co/PORTULAN/serafim-335m-portuguese-pt-sentence-encoder)
  * [`PORTULAN/serafim-900m-portuguese-pt-sentence-encoder`](https://huggingface.co/PORTULAN/serafim-900m-portuguese-pt-sentence-encoder)

```bibtex
@misc{gomes2024serafim,
  title         = {Open Sentence Embeddings for Portuguese with the Serafim PT* encoders family},
  author        = {Lu{\'\i}s Gomes and Ant{\'o}nio Branco and Jo{\~a}o Silva and Jo{\~a}o Rodrigues and Rodrigo Santos},
  year          = {2024},
  eprint        = {2407.19527},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2407.19527}
}
```
