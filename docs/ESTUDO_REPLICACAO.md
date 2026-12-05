# Estudo de viabilidade — replicação do Serafim PT*

Análise realizada em 26/10/2026.

> Este é um relato cronológico das etapas já realizadas. Os caminhos abaixo são relativos à raiz do repositório. Para o estado consolidado e os comandos atuais, use o [README principal](../README.md), o [guia de execução](EXECUCAO.md) e o [plano de próximas etapas](PROXIMOS_PASSOS.md).


## Parecer

O objetivo definido para este trabalho é reproduzir os experimentos de avaliação do artigo com os encoders publicados, buscando resultados próximos aos das tabelas 3 e 4 e explicando eventuais diferenças. Isso é viável, com maior previsibilidade para similaridade semântica (STS) e pendências de protocolo e dados para recuperação de informação (IR).

O caminho é carregar os checkpoints disponibilizados pelos autores, executar as mesmas tarefas nos mesmos conjuntos de teste e comparar as métricas. A primeira execução será com Serafim 100M; a expansão contempla 335M, 900M e os modelos de comparação do artigo, conforme os recursos disponíveis. Repetir o treinamento não é necessário para esse objetivo de reprodução da avaliação e não integra o escopo atual. Não podemos garantir equivalência numérica antes de executar e verificar os protocolos.

O link indicado pelo usuário identifica o checkpoint STS de 100M. Os outros tamanhos e as variantes IR possuem repositórios próprios na coleção Serafim.

## Material examinado

- PDF local: `pdf/Open Sentence Embeddings for Portuguese with the Serafim PT encoders family (1).pdf`.
- Trata-se do preprint arXiv:2407.19527v1, de 28/07/2024, com 12 páginas, de Luís Gomes e colaboradores.
- Foram lidas as seções de metodologia, dados, experimentos, tabelas e referências.
- Foram consultados repositórios públicos dos modelos e bases para verificar disponibilidade e detalhes complementares.
- Na inspeção inicial, `projeto.ipynb` estava vazio. A primeira avaliação foi posteriormente implementada e executada, com saídas preservadas no notebook e versões registradas em `requirements/lock-cuda.txt`.

A análise documental foi complementada pelas execuções descritas abaixo. A máquina tem aproximadamente 31,71 GiB de RAM e uma NVIDIA GeForce RTX 3050 Laptop com 6 GB. A primeira avaliação usou PyTorch para CPU; posteriormente, o ambiente foi configurado com CUDA e validado na GPU.

## Primeira avaliação executada — Serafim 100M / ASSIN2

O notebook `projeto.ipynb` foi executado integralmente, com cinco células de código concluídas e sem erros na execução final. Foram avaliados todos os **2.448 pares de teste** do ASSIN2, preservando os textos e os pesos publicados.

| Referência | Spearman |
| --- | --- |
| Artigo, tabela 3 | 0,8214 |
| CSV original dos autores | 0,821371592641844 |
| Reprodução: cosseno calculado diretamente + SciPy | **0,821370035377794** |
| Conferência com EmbeddingSimilarityEvaluator | 0,8213697746191675 |

**Resultado: a reprodução coincide com o artigo nas quatro casas decimais publicadas.** A diferença absoluta para o CSV dos autores é de aproximadamente **0,0000015573**; para o número arredondado do artigo, **0,0000299646**. Os dois cálculos independentes da avaliação diferem em aproximadamente 0,0000002608.

Essa pequena divergência é compatível com diferenças numéricas entre implementações e ambientes, mas sua causa exata não foi isolada. Nenhuma configuração foi ajustada usando o teste para aproximar o valor publicado.

Configuração utilizada: embeddings float32 de 768 dimensões, mean pooling do checkpoint, limite de 128 tokens e lote de 32. A inferência direta das duas listas de frases levou aproximadamente **69,47 segundos em CPU**, sem incluir download, carregamento e a segunda avaliação de conferência. Pearson adicional: **0,8512185435642942**.

Revisões fixadas:

- Encoder: `e7a455266e3436f89d9509364ffb1a01fd9df999`.
- ASSIN2: `0ff9c86779e06855536d8775ce5550550e1e5a2d`.

Versões principais: Python 3.14.6, PyTorch 2.14.1 (CPU), Sentence Transformers 6.2.0, Transformers 5.21.0, Datasets 5.1.0 e SciPy 1.18.1. A lista completa desse ambiente original está preservada em `resultados/serafim100m_assin2/requirements-cpu-lock.txt`.

Os artefatos estão em `resultados/serafim100m_assin2/`: comparação em CSV, predições por par, registro de execução com hashes e configurações, referência original dos autores e gráfico. A métrica também foi recalculada a partir do CSV exportado e corresponde ao resultado registrado.

Esta conclusão vale para a célula **Serafim 100M × ASSIN2**. As outras bases, os outros tamanhos e a tabela de recuperação de informação ainda não foram avaliados.

## Validação na RTX 3050 — concluída

Foi instalado PyTorch **2.11.0+cu128**, com CUDA 12.8, pelo índice oficial. O driver NVIDIA identificado é 581.86. A disponibilidade de CUDA foi confirmada com uma operação matricial e pela execução completa do encoder em `cuda:0`.

O notebook foi reexecutado com `--device cuda`, preservando o resultado original em CPU. Foram mantidos o hash dos dados, as revisões dos pesos e da base, o pooling, o limite de 128 tokens, embeddings float32 e lote de 32. TF32 permaneceu desabilitado. A conferência entre os arquivos exportados confirmou os mesmos IDs, textos e notas humanas nos 2.448 pares.

| Medição | CPU | RTX 3050 / CUDA |
| --- | --- | --- |
| PyTorch | 2.14.1 | 2.11.0+cu128 |
| Spearman direto | 0,821370035377794 | **0,8213710864024795** |
| Spearman pelo avaliador | 0,8213697746191675 | 0,82137095273673 |
| Inferência direta | 69,47 s | **5,45 s** |
| Pico de memória alocada na GPU | — | 465,11 MiB |
| Coincide com 0,8214 em quatro casas | Sim | **Sim** |

A diferença absoluta de Spearman entre CPU e CUDA foi de aproximadamente **0,0000010510**. A maior diferença de cosseno por par nos CSVs foi de aproximadamente **0,0000005**. O resultado CUDA difere do CSV dos autores em aproximadamente **0,0000005062**.

A razão dos tempos observados foi de **12,75**, mas são duas execuções únicas, sem aquecimento dedicado e com versões diferentes de PyTorch. Os tempos excluem download, carregamento e a segunda avaliação de conferência. Portanto, a medição confirma o funcionamento e a utilidade da GPU neste experimento, sem isolar o efeito do hardware em um benchmark controlado.

Os artefatos CUDA estão em `resultados/serafim100m_assin2_cuda/`; a comparação está em `resultados/comparacao_cpu_cuda.csv` e `.json`. O notebook original em CPU e seu arquivo de versões foram preservados na pasta do resultado CPU. `requirements/lock-cuda.txt` agora registra o ambiente CUDA.

Esta etapa validou a mudança para GPU no ASSIN2. Em seguida foi executado o ASSIN PT-BR, conforme descrito abaixo.

## Segunda base avaliada — Serafim 100M / ASSIN PT-BR

O notebook originalmente separado `projeto_assin_ptbr.ipynb` foi executado integralmente na RTX 3050, com cinco células de código concluídas sem erros. Esse registro foi posteriormente arquivado na pasta de resultados PT-BR e sua avaliação foi incorporada ao notebook principal `projeto.ipynb`. Foram utilizados os **2.000 pares da configuração `ptbr`, divisão `test`, de `nilc-nlp/assin`**, com os textos originais e sem treinamento.

| Referência | Spearman |
| --- | --- |
| Artigo, tabela 3 | **0,7871** |
| CSV original dos autores | 0,7870871975961616 |
| Reprodução direta | **0,7870871975961616** |
| Conferência com EmbeddingSimilarityEvaluator | 0,7870871975961616 |

O Spearman reproduzido coincide com o CSV dos autores na precisão registrada e arredonda para o número publicado no artigo. A diferença para o número arredondado 0,7871 é de aproximadamente 0,0000128024. O Pearson adicional foi 0,7975055016788981. A concordância da correlação não prova que todas as similaridades por par sejam idênticas às dos autores, pois o CSV original contém métricas agregadas.

Foi mantido o encoder no commit `e7a455266e3436f89d9509364ffb1a01fd9df999`. A revisão do ASSIN foi fixada em `6535e48351178e07ade013b05b69f0e35cb28bbb`, com configuração `ptbr`. Os detalhes estão em `config/revisoes/revisoes_assin_ptbr.json` e nos metadados exportados.

As configurações permanecem: embeddings float32 de 768 dimensões, mean pooling, limite de 128 tokens, lote de 32 e TF32 desabilitado. A inferência direta levou **6,47 segundos**, com pico de memória alocada pelo PyTorch de **469,81 MiB**. O tempo exclui download, carregamento e a segunda avaliação de conferência. Foram usadas as mesmas versões do ambiente CUDA já documentado.

Há uma diferença documental de contagem: o PDF menciona aproximadamente 2,5 mil pares de teste por variante do ASSIN, enquanto a [distribuição NILC](https://huggingface.co/datasets/nilc-nlp/assin) informa 2 mil. A execução utilizou integralmente o teste disponibilizado, sem modificar sua composição. A coincidência da métrica fornece evidência favorável à reprodução dessa célula, mas não substitui a documentação de versão e protocolo.

Os artefatos estão em `resultados/serafim100m_assin_ptbr_cuda/`: comparação, predições por par, registro de execução, referência dos autores e gráfico. Os resultados anteriores do ASSIN2 foram preservados.

Ao término dessa etapa havia duas das cinco avaliações STS concluídas. Em seguida foi executado o ASSIN PT-PT no notebook consolidado, conforme descrito abaixo.

## Notebook único e terceira base — ASSIN PT-PT

O ponto de entrada passou a ser **`projeto.ipynb`**, reunindo metodologia, carregamento único do encoder, seções por base, tabela consolidada e a comparação anterior CPU/CUDA. Os notebooks separados foram arquivados nas pastas dos respectivos resultados, preservando as saídas originais.

A opção `--experiment assin-ptpt` realiza inferência somente na base PT-PT. As seções ASSIN2 e PT-BR carregam os resultados existentes e conferem revisões, configurações, IDs, hash dos dados e Spearman recalculado das predições. O resumo indica a origem de cada resultado. Com `--experiment all`, as três bases são reavaliadas com o encoder carregado uma única vez.

**Esclarecimento metodológico:** o treinamento do artigo é sequencial entre tarefas: CT em texto sem rótulos → GISTEmbed em NLI → CoSENT ou AnglE em STS → GISTEmbed em IR. Na etapa STS, os conjuntos de treino das bases são combinados; CoSENT e AnglE são alternativas separadas escolhidas pela validação. O artigo não propõe treinar sucessivamente em ASSIN2, ASSIN PT-BR e ASSIN PT-PT. Neste projeto, avaliamos o mesmo checkpoint final publicado em cada teste, sem atualizar parâmetros. Portanto, até aqui foi reproduzida a avaliação dos pesos disponibilizados, e não o treinamento que os produziu.

O ASSIN PT-PT foi executado na RTX 3050, utilizando todos os **2.000 pares de teste da configuração `ptpt`**, com os mesmos pesos, float32, mean pooling, limite de 128 tokens e lote de 32.

| Referência | Spearman |
| --- | --- |
| Artigo, tabela 3 | **0,8119** |
| CSV dos autores | 0,8118871090104925 |
| Reprodução direta | **0,8118871090104925** |
| Conferência com EmbeddingSimilarityEvaluator | 0,8118871090104925 |

A métrica coincide com o CSV dos autores na precisão registrada e com o artigo nas quatro casas publicadas. A diferença para o valor arredondado do artigo é de aproximadamente **0,0000128910**. Pearson adicional: **0,8123595840889681**. A inferência direta levou **6,27 s**, com pico de memória alocada de **481,17 MiB**, excluindo download, carregamento e a conferência adicional do avaliador.

O commit do modelo permanece `e7a455266e3436f89d9509364ffb1a01fd9df999`; a base ASSIN permanece no commit `6535e48351178e07ade013b05b69f0e35cb28bbb`, agora com configuração `ptpt`. Os detalhes estão em `config/revisoes/revisoes_assin_ptpt.json`. Os artefatos foram salvos em `resultados/serafim100m_assin_ptpt_cuda/`; a tabela conjunta está em `resultados/resumo_sts_100m.csv`.

Ao término dessa etapa havia três das cinco avaliações STS concluídas. As duas bases restantes foram executadas na rodada descrita abaixo.

## STSb em português e IRIS-STS — linha STS do 100M concluída

O notebook principal foi ampliado para as cinco bases. Nesta rodada, apenas STSb em português e IRIS-STS realizaram nova inferência. Os três resultados anteriores foram carregados e conferidos sem alterar seus registros. O encoder foi carregado uma única vez na RTX 3050, mantendo o mesmo commit, embeddings float32, mean pooling, limite de 128 tokens, lote de 32 e TF32 desabilitado.

| Base | Pares de teste | Spearman do artigo | CSV dos autores | Reprodução direta | Avaliador |
| --- | --- | --- | --- | --- | --- |
| STSb em português | 1.379 | **0,8350** | 0,8350147216142669 | **0,8350121025549754** | 0,8350194607038969 |
| IRIS-STS | 556 | **0,8290** | 0,8290070034535971 | **0,8290070034535971** | 0,8290070034535971 |

Os dois resultados coincidem com o artigo nas quatro casas publicadas. No STSb, a diferença absoluta para o CSV dos autores foi **0,0000026191**; o cálculo direto e o avaliador diferiram em **0,0000073581**, dentro da tolerância de conferência de 0,00001 que já era utilizada. Essas pequenas diferenças são compatíveis com efeitos numéricos, mas a causa exata não foi isolada. Nenhuma configuração foi selecionada ou modificada a partir das métricas de teste para buscar aproximação com o artigo.

No IRIS-STS, a métrica direta, o avaliador e o CSV dos autores coincidem na precisão registrada. Igualdade da correlação agregada não comprova igualdade de todas as similaridades por par dos autores.

Preparação das bases:

- STSb: configuração `pt` de `PhilipMay/stsb_multi_mt`, revisão `3acaa3dd8c91649e0b8e627ffad891f059e47c8c`. Os campos `sentence1`, `sentence2` e `similarity_score` foram renomeados para a interface comum, sem modificar textos ou notas. Todos os 1.379 pares do teste foram utilizados, com notas originais float32 em 0–5.
- IRIS-STS: `stjiris/IRIS_sts`, revisão `8adf343d347bdd749118363636419e77426882ce`. Todos os 556 pares de teste foram utilizados. Os nomes das colunas de texto foram adaptados; as notas float64 foram preservadas. No teste, as notas variam aproximadamente entre 0,00513 e 4,99700, dentro da escala 0–5.
- Como essas bases não fornecem um ID de par, foi registrado um identificador sequencial correspondente à posição original no teste. Nenhum par foi removido, embaralhado ou amostrado.
- O tipo original dos rótulos e o mapeamento de colunas foram registrados nos metadados. A leitura dos CSVs usa precisão de ida e volta e restaura o dtype dos rótulos para conferir os hashes.

A inferência direta levou **3,93 s no STSb** e **3,12 s no IRIS-STS**. O pico de memória alocada pelo PyTorch foi de **482,82 MiB** e **542,82 MiB**, respectivamente. Os tempos excluem download, carregamento e a avaliação adicional de conferência.

Os artefatos estão em `resultados/serafim100m_stsb_pt_cuda/` e `resultados/serafim100m_iris_sts_cuda/`. As revisões foram fixadas em `config/revisoes/revisoes_stsb_pt.json` e `config/revisoes/revisoes_iris_sts.json`. O resumo das cinco bases está em `resultados/resumo_sts_100m.csv`, incluindo a origem de cada resultado nesta rodada.

Ao término dessa etapa, a linha do Serafim 100M estava concluída nas cinco avaliações STS, com concordância em quatro casas em todas as bases. A etapa seguinte executou o modelo 335M, conforme descrito abaixo.

## Serafim 335M — validação inicial e quatro bases restantes concluídas

A sequência adotada foi: primeiro ASSIN2; após validar seu resultado e o funcionamento na GPU, executar ASSIN PT-BR, ASSIN PT-PT, STSb em português e IRIS-STS. Os resultados anteriores do 100M foram mantidos. Cada combinação de encoder e base tem sua pasta e suas revisões próprias.

O checkpoint `PORTULAN/serafim-335m-portuguese-pt-sentence-encoder` foi fixado no commit **`a01887015444f7599669c509447c5bdbce958916`**. Ele contém 334.396.416 parâmetros e produz embeddings de **1.024 dimensões**. As configurações publicadas de mean pooling e limite de **128 tokens** foram preservadas; usamos float32, lote de inferência 32 e TF32 desabilitado. O lote de inferência não deve ser confundido com o lote utilizado no treinamento dos autores.

O notebook continua único, agora dividido em grupos 100M e 335M. Cada encoder é carregado uma vez; o 100M é liberado antes de carregar o 335M. As cinco bases do 335M reutilizam as mesmas revisões e os mesmos hashes dos testes utilizados no 100M, permitindo comparação direta entre tamanhos sem refazer os dados.

| Base | Pares | Artigo | CSV dos autores | Reprodução direta | Inferência |
| --- | --- | --- | --- | --- | --- |
| ASSIN2 | 2.448 | **0,8323** | 0,8323475611585354 | **0,8323470718697676** | 15,92 s |
| ASSIN PT-BR | 2.000 | **0,7978** | 0,7977713687011527 | **0,7977719320035619** | 17,94 s |
| ASSIN PT-PT | 2.000 | **0,8210** | 0,8210186770603135 | **0,8210186770603135** | 18,11 s |
| STSb em português | 1.379 | **0,8486** | 0,8485618181849602 | **0,8485613710553667** | 10,42 s |
| IRIS-STS | 556 | **0,8226** | 0,8225747363740773 | **0,8225747363740773** | 8,57 s |

**Todas as cinco métricas coincidem com o artigo nas quatro casas publicadas.** A maior diferença absoluta para os CSVs dos autores foi aproximadamente **0,0000005633**, no ASSIN PT-BR. PT-PT e IRIS-STS coincidem com os CSVs na precisão registrada. Igualdade de correlações agregadas não demonstra igualdade de todas as similaridades por par dos autores.

A conferência com `EmbeddingSimilarityEvaluator` produziu Spearman 0,8323481561630385 no ASSIN2, 0,7977719320035619 no PT-BR, 0,8210186770603135 no PT-PT, 0,8485576719199369 no STSb e 0,8225747363740773 no IRIS-STS. A maior diferença entre os cálculos direto e de conferência foi aproximadamente **0,0000036991**, abaixo da tolerância previamente utilizada de 0,00001. Não houve seleção de configurações a partir dos resultados de teste.

As execuções ocorreram na RTX 3050 de 6 GB. O pico de memória alocada pelo PyTorch variou entre **1.340,08 e 1.439,22 MiB**. Os tempos da tabela excluem download, carregamento e a segunda avaliação de conferência; são medições de execução, sem benchmark controlado.

Os resultados estão em `resultados/serafim335m_*_cuda/`, com predições, comparação, referência original, gráfico e registro de execução. `config/revisoes/revisoes_modelo_335m.json` fixa o encoder; os arquivos `config/revisoes/revisoes_335m_*.json` associam cada teste à revisão desse encoder. Os resumos estão em `resultados/resumo_sts_335m.csv` e `resultados/resumo_sts.csv`, além do resumo 100M já existente.

Ao término dessa etapa, duas linhas da tabela 3 estavam concluídas, totalizando dez avaliações STS (100M e 335M), todas coincidentes com o artigo em quatro casas. Como no artigo, o 335M supera o 100M em quatro bases, mas fica abaixo dele no IRIS-STS. Em seguida foi executada a avaliação inicial 900M / ASSIN2, descrita abaixo.

## Serafim 900M / ASSIN2 — primeira avaliação concluída

Foi executado apenas o teste ASSIN2, com os mesmos **2.448 pares**, revisão e hash já utilizados no 100M e no 335M. Os dez registros de execução anteriores foram preservados. O notebook principal agora contém grupos separados para os três tamanhos; cada encoder é liberado antes do carregamento do seguinte.

O modelo `PORTULAN/serafim-900m-portuguese-pt-sentence-encoder` foi fixado no commit **`8b6aac1431bf56dd4b8f6a27a98ea78d3a7c5d31`**. A arquitetura carregada é **DebertaV2Model**, com **884.593.152 parâmetros** e embeddings de **1.536 dimensões**. Foram preservados mean pooling, limite publicado de 128 tokens, pesos float32 e TF32 desabilitado.

O lote de inferência foi definido como **8 antes de observar a métrica**, para deixar margem de memória na RTX 3050 de 6 GB. Essa configuração difere do lote 32 dos modelos menores e deve ser considerada ao comparar os tempos. Nenhuma configuração foi alterada para forçar concordância com o resultado publicado.

| Referência | Spearman |
| --- | --- |
| Artigo, tabela 3 | **0,8267** |
| CSV original dos autores | 0,8266509159141969 |
| Reprodução direta | **0,8266516661582917** |
| EmbeddingSimilarityEvaluator | 0,8266517873710012 |

**A reprodução coincide com o artigo em quatro casas decimais.** A diferença absoluta para o CSV dos autores foi aproximadamente **0,0000007502**. O cálculo direto e o avaliador diferiram aproximadamente **0,0000001212**, abaixo da tolerância previamente utilizada de 0,00001. A referência dos autores está próxima do limite de arredondamento entre 0,8266 e 0,8267; os valores completos são mantidos nos artefatos para permitir comparação além das quatro casas. O Pearson adicional medido foi 0,8549017430802224.

A inferência direta levou **100,72 segundos** na GPU. O pico de memória alocada pelo PyTorch foi **3.530,38 MiB (aproximadamente 3,45 GiB)**, e o pico reservado pelo alocador foi **3.692 MiB (3,61 GiB)**. O uso total da placa inclui ainda aplicações e sistema; durante a execução, `nvidia-smi` indicou cerca de 5 GB no total. Não houve erro de memória nem fallback para CPU. Os tempos excluem download, carregamento e a segunda avaliação de conferência.

Os artefatos estão em `resultados/serafim900m_assin2_cuda/`. `config/revisoes/revisoes_modelo_900m.json` fixa o encoder e `config/revisoes/revisoes_900m_assin2.json` associa esse encoder ao teste já utilizado. `resultados/resumo_sts_900m.csv` registra ASSIN2 como concluído e as outras quatro bases como pendentes. `resultados/resumo_sts.csv` reúne os três tamanhos, sem imputar métricas às combinações não executadas.

**Situação atual: onze avaliações STS concluídas**, todas coincidentes com o artigo nas quatro casas publicadas. O ASSIN2 confirmou a viabilidade desta configuração 900M na RTX 3050. Permanecem pendentes suas outras quatro bases, os encoders de comparação, a avaliação IR e a reconstrução do treinamento. O próximo passo recomendado é avaliar o 900M no ASSIN PT-BR, mantendo lote 8 e verificando memória e métrica antes de ampliar para as demais bases.

## O que o artigo faz

O trabalho desenvolve encoders que representam frases em vetores. Frases semanticamente próximas devem produzir vetores próximos, permitindo comparar significados por similaridade de cosseno.

Há dois objetivos principais: similaridade textual semântica (STS), avaliada pela correlação entre similaridades calculadas e notas humanas; e recuperação de informação (IR), avaliada pela posição de passagens relevantes em resultados de busca.

Os autores apresentam modelos de 100M, 335M e 900M parâmetros, construídos a partir de encoders já pré-treinados, como Albertina e BERTimbau. Portanto, reproduzir o treinamento Serafim não exige refazer o pré-treinamento linguístico desses modelos base.

O trabalho cobre português brasileiro e europeu. As alegações de estado da arte devem ser entendidas no contexto dos modelos e benchmarks comparados no artigo, e não como uma classificação atual de todos os encoders disponíveis.

## Pipeline original

| Etapa | Dados | Método | Épocas | Resultado |
| --- | --- | --- | --- | --- |
| 1 | Texto português sem rótulos do OPUS | Contrastive Tension com negativos no lote | 1 | Adaptação inicial para embeddings |
| 2 | NLI: MNLI e SNLI traduzidos do PLUE | GISTEmbed em triplas âncora/positivo/negativo | 10 | Refinamento supervisionado |
| 3 | Treinos das bases STS combinados | CoSENT e AnglE, em execuções separadas | 20 por alternativa | Escolha do modelo STS pela validação |
| 4 | Triplas de recuperação do mMARCO | GISTEmbed | 1 | Modelo especializado em IR |

Nas etapas 2 e 3, os autores combinam as validações STS para selecionar checkpoints. A etapa 4 parte do resultado anterior. TSDAE e Multiple Negatives Ranking foram explorados, mas não compõem a sequência final apresentada.

GISTEmbed utiliza também um modelo guia, aumentando o uso de memória e processamento. O artigo descreve esse guia como um modelo intermediário pequeno, treinado com combinação de outros métodos, sem fornecer uma receita completa para reconstruí-lo exatamente.

## Dados e escala

Na etapa não supervisionada, os corpora escolhidos são EUbookshop v2, Europarl v8, TED2020 v1 e Tatoeba v2023-04-12. Somados os volumes informados no PDF, são aproximadamente 6,729 milhões de frases e 160,4 milhões de tokens.

Na etapa NLI, os autores convertem pares de inferência textual em aproximadamente 534 mil triplas. Entailment fornece positivos; contradiction fornece negativos. Precisaríamos fixar como combinar múltiplos positivos e negativos para a mesma âncora.

Para STS, utilizam ASSIN em português europeu e brasileiro, ASSIN2, STSb Multi MT em português e IRIS-STS, de domínio jurídico. São bases relativamente pequenas, tornando essa parte a mais acessível para uma reprodução acadêmica.

Para IR, o artigo informa 8,8 milhões de passagens e cerca de 40 milhões de triplas de treino no mMARCO. Essa etapa aumenta muito o custo de preparação, armazenamento, treinamento e avaliação.

## Recursos públicos verificados

- [Serafim 100M STS](https://huggingface.co/PORTULAN/serafim-100m-portuguese-pt-sentence-encoder): pesos, tokenizador, configurações e resultados de avaliação disponíveis. O repositório consultado tem aproximadamente 437 MB, o que não representa o consumo total de RAM em execução.
- [Serafim 100M IR](https://huggingface.co/PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir): variante para recuperação, com instruções para Sentence Transformers. Os dois modelos consultados indicam licença MIT.
- [ASSIN2](https://huggingface.co/datasets/nilc-nlp/assin2): dados disponibilizados em Parquet, com divisões de treino, validação e teste.
- [Organização NILC](https://huggingface.co/nilc-nlp/datasets): lista também o repositório `nilc-nlp/assin`.
- [STSb Multi MT](https://huggingface.co/datasets/PhilipMay/stsb_multi_mt): repositório público da base traduzida, incluindo português.
- [IRIS-STS](https://huggingface.co/datasets/stjiris/IRIS_sts): repositório público com dados jurídicos de similaridade.
- [PLUE](https://github.com/ju-resplande/PLUE): repositório público citado no artigo para os dados traduzidos de inferência.
- [mMARCO](https://huggingface.co/datasets/unicamp-dl/mmarco): disponibiliza triplas, consultas e coleção em português. A página alerta que seu carregador usa script Python; a forma de acesso deve ser adaptada e validada com as versões de bibliotecas escolhidas.

Disponibilidade das páginas não equivale à validação de todos os downloads ou à reconstrução dos arquivos exatos usados pelos autores.

## Resultados de referência

Valores transcritos das tabelas 3 e 4 do PDF local. São resultados dos autores, não medições deste projeto.

| Modelo STS | IRIS-STS | STSb | ASSIN PT-PT | ASSIN PT-BR | ASSIN2 |
| --- | --- | --- | --- | --- | --- |
| Serafim 100M | 0,8290 | 0,8350 | 0,8119 | 0,7871 | 0,8214 |
| Serafim 335M | 0,8226 | 0,8486 | 0,8210 | 0,7978 | 0,8323 |
| Serafim 900M | 0,8231 | 0,8570 | 0,8307 | 0,7883 | 0,8267 |

A métrica acima é Spearman. Na tabela de IR, o MRR@10 informado é 0,8118 para Serafim 100M IR, 0,8278 para 335M IR e 0,8539 para 900M IR.

Spearman não é acurácia. Um valor de 0,8214 não significa 82,14% de classificações corretas. O fato de o modelo maior não vencer em todas as bases também permite estudar a relação entre custo e desempenho.

Há uma evidência adicional favorável à reprodução: o [CSV original do ASSIN2](https://huggingface.co/PORTULAN/serafim-100m-portuguese-pt-sentence-encoder/blob/main/eval/similarity_evaluation_assin2-test_results.csv) registra `cosine_spearman = 0.821371592641844`, que arredonda exatamente para **0,8214**, conforme a tabela 3. Isso confirma a correspondência desse registro com o número publicado e identifica a combinação cosseno + Spearman como referência para essa célula. Ainda precisamos calcular o resultado de forma independente.

O card do modelo 100M descreve mean pooling, embeddings com 768 dimensões e comprimento máximo de 128 tokens. A execução deve carregar e registrar as configurações do checkpoint, preservando seu processamento original.

## Limitações para reprodução fiel

1. **Diferença na contagem do ASSIN2:** o artigo menciona cerca de 3 mil pares no teste; o repositório NILC consultado informa 2.448. Precisamos registrar os arquivos, revisões e contagens utilizados e verificar se correspondem à avaliação original. A diferença documental, sozinha, não prova que sejam conjuntos diferentes.
2. **Teste IR traduzido pelos autores:** o artigo relata tradução própria das consultas de teste do TREC DL 2019 usando Google Translate. A tradução exata não foi localizada nas fontes examinadas; refazê-la hoje pode alterar resultados.
3. **Protocolo IR incompleto no texto:** precisamos confirmar o universo de passagens candidatas, o tratamento dos graus de relevância, os julgamentos e a configuração do avaliador. Utilizar a mesma métrica com outro conjunto de candidatos não gera comparação equivalente.
4. **Configurações de inferência e ambiente:** fixar revisão do checkpoint e dos dados, versões de bibliotecas, pooling, truncamento e precisão numérica. Os CSVs originais servem como referência; não substituem o cálculo independente das métricas.
5. **Escala e hardware:** não temos ainda uma medição de tempo ou memória nesta máquina. Avaliar modelos sequencialmente reduz a memória necessária, mas a coleção IR continua volumosa. Custos das etapas de treinamento descritas anteriormente não são requisitos desta reprodução da avaliação.

As lacunas relativas ao modelo guia e aos hiperparâmetros de treinamento só seriam obstáculos caso o objetivo passasse a incluir a reconstrução dos pesos.

## Escopos possíveis

| Escopo | Viabilidade | Condições |
| --- | --- | --- |
| Demonstração de similaridade com Serafim 100M pronto | Alta | Instalar dependências e baixar pesos; CPU é uma opção, sujeita à memória disponível |
| Reprodução da avaliação STS | Alta | Fixar revisões, divisões e protocolo; conferir proximidade com a tabela original |
| Reprodução parcial de treinamento em STS | Viável | Usar encoder base, treino/validação separados e preferencialmente GPU |
| Pipeline completo do modelo 100M | Condicional | Preparar milhões de exemplos, obter GPU e resolver lacunas metodológicas |
| Todas as etapas nos três tamanhos | Sem viabilidade local confirmada | Exige planejamento computacional e experimental próprio |
| Mesmos números em todas as tabelas | Não garantido | Depende de dados, configurações e protocolo equivalentes |

## Proposta para este projeto

1. Montar o notebook com versões fixadas, identificação de CPU/GPU, revisões dos modelos e dados e registro das configurações de inferência.
2. Validar a primeira célula da tabela 3 com Serafim 100M no teste do ASSIN2, usando similaridade de cosseno e Spearman. Meta de referência: 0,8214.
3. Completar a linha do Serafim 100M nas cinco avaliações STS: IRIS-STS, STSb em português, ASSIN PT-PT, ASSIN PT-BR e ASSIN2.
4. Executar os modelos 335M e 900M e os encoders de comparação das tabelas 3 e 5, sequencialmente e conforme a memória disponível. Registrar qualquer combinação que não puder ser executada.
5. Reconstruir o protocolo da tabela 4, incluindo tradução de teste, conjunto de passagens candidatas e julgamentos de relevância; avaliar as variantes IR com MRR@10 quando houver condições de comparação.
6. Exportar métricas, configurações e uma tabela de resultados publicados versus reproduzidos, com diferenças absolutas e análise das divergências.

Os modelos de comparação devem ser os identificados no próprio artigo. Acrescentar modelos novos ou referências lexicais não é necessário para o objetivo atual.

Para cada modelo, calcular embeddings, similaridade de cosseno e correlação de Spearman no teste. Registrar tempo, tamanho do lote, comprimento máximo, versões e revisões. Apresentar tabela com valor do artigo, valor reproduzido e diferença, quando os protocolos forem comparáveis.

Os pesos publicados permanecem fixos durante a avaliação. O conjunto de teste será usado para medir os resultados; não será usado para ajustar pesos ou selecionar configurações que artificialmente aproximem as métricas das publicadas. A proximidade será relatada pelas diferenças observadas, sem prometer antecipadamente uma tolerância que ainda não foi validada.

As bibliotecas previstas são PyTorch, Transformers, Sentence Transformers, Datasets, SciPy, pandas, matplotlib e Jupyter. As versões devem ser escolhidas e verificadas na implementação.

A entrega é um notebook reproduzível e um relatório comparativo das avaliações do artigo. Cada resultado deve ser marcado como reproduzido em protocolo equivalente, obtido sob protocolo adaptado ou ainda pendente, conforme a evidência disponível. Uma eventual adaptação de IR deve ser explicitada, pois altera a interpretação da comparação com a tabela original.

## Fontes principais

- PDF local, especialmente seções 3–5 e tabelas 3–5.
- [Preprint correspondente](https://arxiv.org/abs/2407.19527).
- [Configuração publicada do treinamento STS 100M](https://huggingface.co/PORTULAN/serafim-100m-portuguese-pt-sentence-encoder/blob/main/train-config.yaml).
- [Card do modelo STS 100M](https://huggingface.co/PORTULAN/serafim-100m-portuguese-pt-sentence-encoder).
- [Card do modelo IR 100M](https://huggingface.co/PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir).
- Repositórios de dados vinculados acima.
