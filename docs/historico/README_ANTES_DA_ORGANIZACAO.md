> Arquivo histórico anterior à reorganização. Seus comandos e caminhos são antigos; use o [README atual](../../README.md).

# Reprodução do Serafim PT*

Reprodução das avaliações dos encoders Serafim 100M, 335M e da avaliação inicial 900M / ASSIN2 na tabela 3 do artigo [Open Sentence Embeddings for Portuguese with the Serafim PT* encoders family](https://arxiv.org/abs/2407.19527), reunidas no notebook principal **`projeto.ipynb`**.

O notebook carrega cada checkpoint uma vez e organiza as avaliações por tamanho e base. Cada encoder é liberado antes de carregar o próximo na GPU. A execução pode ser feita uma etapa por vez: a combinação selecionada realiza inferência; as outras seções exibem e conferem os resultados anteriores. Os CSVs e metadados ficam separados por modelo e base.

## Treinamento do artigo e escopo da reprodução

O artigo treina os modelos sequencialmente: encoder base → CT em texto sem rótulos → GISTEmbed em NLI → CoSENT ou AnglE em STS. A etapa posterior com GISTEmbed em dados de recuperação produz a variante IR. Na etapa STS, os conjuntos de treino das bases são combinados; CoSENT e AnglE são alternativas treinadas separadamente e escolhidas pela validação.

Este projeto utiliza o checkpoint STS final publicado e reproduz suas avaliações, sem atualizar os pesos entre bases. Avaliar ASSIN2, ASSIN PT-BR e ASSIN PT-PT em sequência no notebook não constitui treinamento sequencial. A reconstrução do treinamento original é um escopo adicional, ainda não implementado.

## Resultado obtido

| Medição | Spearman | Inferência |
| --- | --- | --- |
| Artigo | 0,8214 | — |
| CSV dos autores | 0,8213715926 | — |
| Reprodução CPU | **0,8213700354** | 69,47 s |
| Reprodução RTX 3050 / CUDA | **0,8213710864** | 5,45 s |

As duas execuções do ASSIN2 coincidem nas quatro casas decimais do artigo. Foram utilizados os mesmos 2.448 pares, revisões dos pesos e dados, lote de 32 e inferência float32. A conferência pelo avaliador do Sentence Transformers produziu 0,8213697746 em CPU e 0,8213709527 em GPU. Não houve treinamento nem ajuste de parâmetros no teste.

Na GPU, o pico de memória alocada pelo PyTorch foi de **465,11 MiB**. A diferença de Spearman CPU/CUDA foi de aproximadamente **0,00000105**. A inferência foi cerca de **12,75 vezes mais rápida nesta comparação**, com versões diferentes de PyTorch e apenas uma execução por dispositivo; esse fator não deve ser tratado como benchmark controlado. Os tempos excluem download, carregamento e a segunda avaliação de conferência.

### ASSIN PT-BR — concluído

| Medição | Spearman |
| --- | --- |
| Artigo | **0,7871** |
| CSV dos autores | 0,7870871975961616 |
| Reprodução na RTX 3050 | **0,7870871975961616** |
| Conferência pelo avaliador | 0,7870871975961616 |

O Spearman calculado coincide com o CSV dos autores na precisão registrada e com as quatro casas do artigo. Foram avaliados os **2.000 pares de teste PT-BR**, mantendo os pesos e configurações já utilizados no ASSIN2. A inferência direta levou **6,47 s**, com pico de memória alocada de **469,81 MiB**. Esses tempos excluem download, carregamento e a segunda avaliação de conferência. Igualdade da métrica não demonstra igualdade de todas as predições originais, que não estão disponíveis no CSV de referência.

### ASSIN PT-PT — concluído

Foram avaliados **2.000 pares de teste PT-PT**, com o mesmo checkpoint e a mesma revisão do repositório ASSIN utilizada no PT-BR. O Spearman direto e o avaliador produziram **0,8118871090104925**, coincidindo com o CSV dos autores e arredondando para **0,8119**, conforme o artigo. A inferência levou **6,27 s** na RTX 3050, com pico de memória alocada de **481,17 MiB**.

| Base | Spearman do artigo | Reproduzido na GPU |
| --- | --- | --- |
| ASSIN2 | 0,8214 | 0,8213710864 |
| ASSIN PT-BR | 0,7871 | 0,7870871976 |
| ASSIN PT-PT | 0,8119 | 0,8118871090 |
| STSb em português | 0,8350 | 0,8350121026 |
| IRIS-STS | 0,8290 | 0,8290070035 |

### STSb em português e IRIS-STS — concluídos

| Base | Pares de teste | Spearman dos autores | Reproduzido | Inferência na GPU |
| --- | --- | --- | --- | --- |
| STSb em português | 1.379 | 0,8350147216 | **0,8350121026** | 3,93 s |
| IRIS-STS | 556 | 0,8290070035 | **0,8290070035** | 3,12 s |

No STSb, a diferença para a métrica dos autores foi de aproximadamente **0,00000262**. A conferência com o avaliador do Sentence Transformers produziu 0,8350194607; ambos os cálculos arredondam para 0,8350. No IRIS-STS, os dois cálculos e o CSV dos autores coincidem na precisão registrada. Não houve ajuste de parâmetros para aproximar esses resultados. Os tempos excluem download, carregamento e a segunda avaliação de conferência.

**As cinco avaliações STS do Serafim 100M estão concluídas**, todas coincidentes com o artigo em quatro casas. Os resultados do 335M estão na seção seguinte.

### Serafim 335M — cinco bases concluídas

Primeiro foi validado ASSIN2; em uma segunda rodada foram executadas as quatro bases restantes, mantendo o resultado inicial. O checkpoint foi fixado no commit `a01887015444f7599669c509447c5bdbce958916`. Cada base reutiliza exatamente a mesma revisão e os mesmos pares de teste da avaliação 100M.

| Base | Artigo | Reprodução 335M | Inferência na GPU |
| --- | --- | --- | --- |
| ASSIN2 | 0,8323 | **0,8323470719** | 15,92 s |
| ASSIN PT-BR | 0,7978 | **0,7977719320** | 17,94 s |
| ASSIN PT-PT | 0,8210 | **0,8210186771** | 18,11 s |
| STSb em português | 0,8486 | **0,8485613711** | 10,42 s |
| IRIS-STS | 0,8226 | **0,8225747364** | 8,57 s |

Todas as avaliações 335M coincidem com o artigo em quatro casas. As diferenças absolutas para os CSVs dos autores ficaram entre zero e aproximadamente **0,0000005633**. A conferência pelo avaliador do Sentence Transformers também passou em todas as bases. O pico de memória alocada ficou entre **1.340,08 e 1.439,22 MiB**, mantendo float32 e lote de 32. Tempos excluem download, carregamento e a avaliação adicional de conferência.

**As linhas STS dos modelos 100M e 335M estão concluídas: dez avaliações.** O 335M teve correlação maior em quatro bases; no IRIS-STS, o 100M foi melhor, reproduzindo o comportamento apresentado no artigo. A avaliação inicial do 900M está descrita abaixo.

### Serafim 900M / ASSIN2 — concluído

| Medição | Spearman |
| --- | --- |
| Artigo | **0,8267** |
| CSV dos autores | 0,8266509159141969 |
| Reprodução direta na RTX 3050 | **0,8266516661582917** |
| Conferência pelo avaliador | 0,8266517873710012 |

O resultado coincide com o artigo em quatro casas; a diferença para o CSV dos autores foi de aproximadamente **0,0000007502**. Usamos os mesmos 2.448 pares de teste já avaliados nos modelos menores, com float32, lote 8, mean pooling e limite de 128 tokens.

A inferência direta levou **100,72 s**. O pico de memória alocada pelo PyTorch foi de **3.530,38 MiB (3,45 GiB)**, com **3.692 MiB (3,61 GiB)** reservados pelo alocador. Esses números não representam o uso total da placa por sistema e outras aplicações. O tempo exclui download, carregamento e a segunda avaliação de conferência. Não houve erro de memória ou fallback para CPU.

O checkpoint foi fixado em `8b6aac1431bf56dd4b8f6a27a98ea78d3a7c5d31`. Os dez registros anteriores foram preservados. Temos **onze avaliações STS concluídas**, todas coincidentes com o artigo nas quatro casas publicadas. As outras quatro bases do 900M, os encoders de comparação, a avaliação IR e a reconstrução do treinamento continuam pendentes. O funcionamento do ASSIN2 na GPU não garante, por si só, o mesmo consumo de memória em outras bases.

## Executar no Windows

Use Python 3.14 e o ambiente virtual do projeto. Após a primeira execução, `requirements-lock.txt` registra as versões efetivamente utilizadas.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe executar_notebook.py --experiment all --device cuda
```

O comando acima repete as onze combinações implementadas: cinco bases para 100M, cinco para 335M e apenas ASSIN2 para 900M, carregando cada encoder uma vez. Também é possível abrir `projeto.ipynb` no VS Code, selecionar o Python da `.venv`, definir a lista `EXECUTAR` e executar as células. A execução por script utiliza o mesmo interpretador e salva o notebook com suas saídas, sem precisar registrar um kernel global.

O ambiente foi configurado com PyTorch 2.11.0 + CUDA 12.8, obtido pelo [índice oficial do PyTorch](https://download.pytorch.org/whl/cu128/torch/). O arquivo de versões inclui esse índice para permitir reinstalar a variante CUDA. A RTX 3050 foi reconhecida e validada com uma operação matricial em GPU.

`--device cuda` exige a GPU e falha explicitamente caso CUDA esteja indisponível. `--device cpu` seleciona o processador; sem a opção, a seleção é automática. A pasta de resultados é definida pelo dispositivo utilizado:

- CPU: `resultados/serafim100m_assin2/`.
- CUDA: `resultados/serafim100m_assin2_cuda/`.

O notebook e as versões da primeira execução em CPU estão preservados em `resultados/serafim100m_assin2/projeto_cpu.ipynb` e `requirements-cpu-lock.txt`, na mesma pasta. Os arquivos `resultados/comparacao_cpu_cuda.csv` e `.json` registram a comparação após a execução CUDA. As versões de PyTorch diferem entre as execuções; a razão de tempos observada não é um benchmark controlado apenas do hardware.

Na primeira execução, o código acessa o Hugging Face para baixar os pesos públicos, os dados e a referência dos autores. O cache fica em `.cache/`, ignorado pelo Git. `revisoes.json` fixa os commits do encoder e da base; execuções posteriores reutilizam esses commits. Não é necessário token para os repositórios públicos utilizados.

### Executar uma etapa por vez

```powershell
.\.venv\Scripts\python.exe executar_notebook.py --experiment 900m-assin2 --device cuda
```

Esse comando executa o notebook principal e realiza nova inferência apenas no Serafim 900M / ASSIN2. As seções anteriores carregam os registros já exportados, conferindo revisão, configuração, hash dos dados e Spearman recalculado das predições. A saída identifica a origem de cada resultado. As outras quatro bases do 900M aparecem como pendentes, sem métricas imputadas.

As opções do 100M são `assin2`, `assin-ptbr`, `assin-ptpt`, `stsb-pt` e `iris-sts`. Para 335M, use os mesmos nomes com o prefixo `335m-`, por exemplo `335m-assin2` e `335m-iris-sts`. Para 900M, está implementada apenas `900m-assin2`, que é o padrão desta etapa. É possível selecionar várias combinações no mesmo comando; `all` deve ser usado sozinho.

Após a validação do ASSIN2, as quatro bases restantes do 335M podem ser executadas com:

```powershell
.\.venv\Scripts\python.exe executar_notebook.py --experiment 335m-assin-ptbr 335m-assin-ptpt 335m-stsb-pt 335m-iris-sts --device cuda
```

Os arquivos de revisão do 335M reutilizam os mesmos commits dos dados já avaliados no 100M, com um checkpoint de encoder próprio, fixado em `revisoes_modelo_335m.json`. O 335M usa embeddings de 1.024 dimensões, mean pooling, limite de 128 tokens e float32. O lote de inferência permanece 32; ele não é o lote de treinamento informado no card do modelo.

O 900M usa DeBERTa, embeddings de 1.536 dimensões, mean pooling e limite de 128 tokens. Os pesos permanecem em float32, com TF32 desabilitado. Seu lote de inferência é **8**, escolhido antes da avaliação para deixar margem de memória na RTX 3050 de 6 GB. Esse lote diferente deve ser considerado ao comparar tempos entre modelos. `revisoes_modelo_900m.json` fixa o encoder e `revisoes_900m_assin2.json` reutiliza a mesma revisão de teste do ASSIN2 já avaliada nos modelos menores.

Os arquivos `revisoes_assin_ptbr.json` e `revisoes_assin_ptpt.json` fixam explicitamente as configurações `ptbr` e `ptpt`, com a mesma revisão do repositório ASSIN e o mesmo commit do encoder 100M.

Cada variante do ASSIN usa todos os **2.000 pares de teste**. O artigo menciona 2,5 mil; a distribuição NILC informa 2 mil por variante. A diferença documental é registrada sem amostragem ou alterações nos dados. O resumo conjunto é salvo em `resultados/resumo_sts_100m.csv`.

STSb usa a configuração `pt` de `PhilipMay/stsb_multi_mt`, com **1.379 pares de teste**. IRIS-STS usa o teste de `stjiris/IRIS_sts`, com **556 pares**. Os nomes das colunas são adaptados à interface comum e, como essas bases não têm ID, a posição original no teste é registrada como identificador. Textos, notas e ordem são preservados; as notas permanecem em 0–5. O dtype original é registrado e preservado, incluindo os rótulos float64 do IRIS-STS. As revisões estão em `revisoes_stsb_pt.json` e `revisoes_iris_sts.json`.

## Protocolo

- Pesos publicados dos encoders STS Serafim 100M, 335M e 900M da organização PORTULAN, sem treinamento.
- Todos os 2.448 pares do teste `nilc-nlp/assin2` e os 2.000 pares de teste de cada configuração `ptbr` e `ptpt` de `nilc-nlp/assin`, com textos originais.
- Todos os 1.379 pares do STSb em português e os 556 pares do IRIS-STS, sem reescalar ou arredondar as notas originais.
- Mean pooling e truncamento conforme checkpoint, embeddings float32 de 768 dimensões no 100M, 1.024 no 335M e 1.536 no 900M.
- Similaridade de cosseno por par e Spearman em relação às notas humanas.
- Verificação adicional com `EmbeddingSimilarityEvaluator`, sem ajustar o modelo ou selecionar parâmetros no teste.

O artigo informa aproximadamente 3 mil pares no teste; a distribuição NILC usada tem 2.448. A contagem, o hash dos dados e as revisões ficam registrados. A correspondência numérica com o resultado original deve ser avaliada a partir da execução.

## Arquivos

| Arquivo | Conteúdo |
| --- | --- |
| `projeto.ipynb` | Notebook principal: metodologia, mesmo encoder, avaliações por base e tabela consolidada |
| `avaliacao.py` | Carregamento, verificações, métricas e exportação |
| `executar_notebook.py` | Execução integral com o Python atual |
| `comparar_dispositivos.py` | Conferência de pesos, dados, configurações, métricas e tempos CPU/CUDA |
| `revisoes.json` | Commits dos pesos e dados |
| `revisoes_assin_ptbr.json` | Mesmo commit do encoder e revisão/configuração do ASSIN PT-BR |
| `revisoes_assin_ptpt.json` | Mesmo commit do encoder e revisão/configuração do ASSIN PT-PT |
| `revisoes_stsb_pt.json` | Mesmo commit do encoder e revisão/configuração do STSb em português |
| `revisoes_iris_sts.json` | Mesmo commit do encoder e revisão do IRIS-STS |
| `revisoes_modelo_335m.json` | ID e commit do encoder 335M |
| `revisoes_335m_*.json` | Checkpoint 335M e mesmas revisões dos dados utilizados no 100M |
| `revisoes_modelo_900m.json` | ID e commit do encoder 900M |
| `revisoes_900m_assin2.json` | Checkpoint 900M e mesma revisão do teste ASSIN2 |
| `requirements-lock.txt` | Versões instaladas na execução |
| `resultados/serafim100m_assin2/comparacao.csv` | Métrica publicada, reproduzida e diferenças |
| `resultados/serafim100m_assin2/predicoes.csv` | Similaridade calculada para cada par do teste |
| `resultados/serafim100m_assin2/execucao.json` | Ambiente, configurações, hashes e métricas |
| `resultados/serafim100m_assin2/referencia_autores.csv` | Cópia do registro original no commit dos pesos |
| `resultados/serafim100m_assin2/similaridade.png` | Relação entre notas humanas e similaridades |
| `resultados/serafim100m_assin2_cuda/` | Os mesmos artefatos referentes à execução na RTX 3050 |
| `resultados/comparacao_cpu_cuda.csv` | Spearman, tempo e memória das duas execuções |
| `resultados/comparacao_cpu_cuda.json` | Conferências de equivalência, diferenças e limites da comparação |
| `resultados/serafim100m_assin_ptbr_cuda/` | Comparação, predições, metadados, referência e gráfico do ASSIN PT-BR |
| `resultados/serafim100m_assin_ptpt_cuda/` | Os mesmos artefatos referentes ao ASSIN PT-PT |
| `resultados/serafim100m_stsb_pt_cuda/` | Comparação, predições, metadados, referência e gráfico do STSb em português |
| `resultados/serafim100m_iris_sts_cuda/` | Os mesmos artefatos referentes ao IRIS-STS |
| `resultados/resumo_sts_100m.csv` | Resumo das cinco bases, com origem de cada resultado na rodada |
| `resultados/serafim335m_*_cuda/` | Comparação, predições, metadados, referência e gráfico por base do 335M |
| `resultados/resumo_sts_335m.csv` | Situação e resultados das cinco bases do 335M |
| `resultados/serafim900m_assin2_cuda/` | Predições, métricas, configuração, referência e gráfico do 900M / ASSIN2 |
| `resultados/resumo_sts_900m.csv` | Primeira avaliação 900M e quatro bases pendentes |
| `resultados/resumo_sts.csv` | Resumo conjunto dos três tamanhos, com pendências explícitas |

Os notebooks separados anteriores foram arquivados nas pastas de seus resultados (`projeto_assin2.ipynb` e `projeto_assin_ptbr.ipynb`). São registros históricos; o ponto de entrada atual é `projeto.ipynb`.

O estudo de viabilidade e o plano das próximas avaliações estão em `ESTUDO_REPLICACAO.md`.
