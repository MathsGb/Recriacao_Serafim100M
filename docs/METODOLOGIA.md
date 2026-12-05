# Metodologia e limites

## Referência e objetivo

O estudo usa o preprint **arXiv:2407.19527v1**, de 28/07/2024, disponível na pasta [pdf/](../pdf/). O objetivo atual é reproduzir as avaliações dos checkpoints públicos da família Serafim, aproximando as métricas das tabelas do artigo.

Não foi reconstruído o processo de treinamento que gerou os pesos. Até agora foram avaliadas onze combinações de encoder e base STS.

## Treinamento sequencial do artigo

| Etapa | Dados e método | Épocas descritas no artigo | Produto |
| --- | --- | --- | --- |
| 1 | Texto português sem rótulos, com Contrastive Tension | 1 | Adaptação inicial do encoder |
| 2 | NLI convertido em triplas, com GISTEmbed e modelo guia | 10 | Refinamento supervisionado |
| 3 | Conjuntos de treino STS combinados, com CoSENT ou AnglE em alternativas separadas | 20 por alternativa | Checkpoint STS selecionado pela validação |
| 4 | Triplas de recuperação, com GISTEmbed | 1 | Variante IR |

O [README contém o diagrama completo](../README.md#fluxo-de-treinamento-do-artigo). A tabela também está na primeira célula Markdown do notebook, de ID `metodologia-e-fluxo`. Nenhuma dessas quatro etapas de treinamento foi executada neste projeto.

O artigo não descreve treinar primeiro em ASSIN2, depois em ASSIN PT-BR e depois em ASSIN PT-PT. A terceira etapa combina os conjuntos de treino STS; as avaliações de teste são feitas separadamente por base.

Neste projeto, os pesos finais de cada tamanho permanecem fixos entre bases. A ordem das células do notebook organiza a avaliação; ela não representa treinamento sequencial.

## Dados efetivamente avaliados

| Base | Repositório e configuração | Teste | Escala das notas |
| --- | --- | ---: | --- |
| ASSIN2 | `nilc-nlp/assin2`, padrão | 2.448 pares | 1–5 |
| ASSIN PT-BR | `nilc-nlp/assin`, `ptbr` | 2.000 pares | 1–5 |
| ASSIN PT-PT | `nilc-nlp/assin`, `ptpt` | 2.000 pares | 1–5 |
| STSb em português | `PhilipMay/stsb_multi_mt`, `pt` | 1.379 pares | 0–5 |
| IRIS-STS | `stjiris/IRIS_sts`, padrão | 556 pares | 0–5 |

Usamos todos os pares do teste, sem amostragem, limpeza, deduplicação ou alteração de textos. Treino e validação não são usados para ajustar o modelo ou escolher configurações a partir das métricas de teste.

Diferenças documentais importantes:

- O PDF menciona cerca de 3 mil pares no teste ASSIN2; a distribuição utilizada contém 2.448.
- O PDF menciona cerca de 2,5 mil pares de teste por variante do ASSIN; a distribuição utilizada contém 2 mil.
- Essas contagens foram registradas, não modificadas para buscar os números publicados.
- As revisões dos dados são idênticas entre tamanhos nas bases já avaliadas.

O código adapta nomes de colunas à interface `premise`, `hypothesis`, `relatedness_score`. STSb e IRIS não fornecem ID de par: usamos a posição original no teste, começando em 1. Os tipos dos rótulos são preservados: float32 nas bases NILC e STSb, float64 no IRIS. Os metadados registram mapeamento, contagem, escala e hash dos dados.

## Encoders e inferência

| Encoder | Arquitetura carregada | Dimensão | Limite de tokens | Lote de inferência |
| --- | --- | ---: | ---: | ---: |
| Serafim 100M | BERT | 768 | 128 | 32 |
| Serafim 335M | BERT | 1.024 | 128 | 32 |
| Serafim 900M | DeBERTa v2 | 1.536 | 128 | 8 |

Todos usam o checkpoint publicado, mean pooling, float32 e modo de avaliação. TF32 é desabilitado quando usamos CUDA. O lote 8 do 900M foi escolhido por memória antes de observar o resultado; não foi ajustado para forçar concordância. Esses lotes são de inferência, não os lotes de treinamento descritos pelos autores.

Os commits ficam em [config/revisoes/](../config/revisoes/). O código deve localizar esses arquivos; não se deve atualizar para a revisão mais recente durante uma comparação já estabelecida.

## Métricas

Cada frase é codificada independentemente. Os embeddings são normalizados e a similaridade de cosseno é calculada por par. Calculamos **Spearman** entre as similaridades e as notas humanas. Uma transformação linear da escala das notas não é necessária para essa correlação; as notas originais permanecem intactas.

O resultado também é conferido com `EmbeddingSimilarityEvaluator` do Sentence Transformers. A tolerância utilizada entre esses dois cálculos é de `1e-5`; diferenças pequenas são registradas, sem substituir a medição pelo número esperado. Pearson é exportado como diagnóstico adicional, mas não é a métrica de comparação da tabela 3.

Cada comparação mantém:

- valor arredondado da tabela do artigo;
- valor completo do CSV dos autores, obtido do mesmo commit do encoder;
- valor calculado a partir das predições;
- valor da conferência pelo avaliador;
- diferenças absolutas e indicador de coincidência em quatro casas.

**Spearman não é acurácia.** Um valor de 0,8267 não significa 82,67% de exemplos classificados corretamente. Igualdade da correlação agregada também não comprova igualdade de cada predição original dos autores.

## O que foi preservado para auditoria

Para cada execução, mantemos `predicoes.csv`, `execucao.json`, `comparacao.csv`, `referencia_autores.csv` e `similaridade.png`. Os metadados incluem revisões, versões das bibliotecas, dispositivo, precisão, parâmetros do encoder, hash dos dados e tempos. O código recalcula as métricas dos CSVs para conferir consistência.

Os hashes dos dados usam uma representação canônica com ordem e colunas definidas. Ao reler CSV, o tipo original do rótulo é restaurado para a comparação do hash, pois o formato CSV não preserva dtypes.

O modo de consulta não altera os registros originais; apenas os lê e confere. No notebook, a origem indica `resultado anterior conferido` ou `executado nesta rodada`.

## Limites das conclusões atuais

As onze avaliações concluídas coincidem com o artigo em quatro casas, mas algumas diferem dos CSVs dos autores nas casas seguintes. A causa exata de cada diferença numérica não foi isolada. Não houve busca de configuração pelo teste.

Os tempos excluem download, carregamento e a segunda avaliação de conferência. Existem diferenças de tamanho, arquitetura, lote e, no controle CPU inicial, versão do PyTorch. Portanto, os tempos são observações de execução, não um benchmark controlado apenas do hardware.

A memória alocada/reservada pelo PyTorch não corresponde ao uso total da GPU. O funcionamento do 900M no ASSIN2 não garante o mesmo consumo em textos de outras bases.

As alegações de estado da arte do artigo se referem aos encoders e benchmarks comparados naquela publicação; não constituem uma classificação atual de todos os modelos existentes.

## Recuperação de informação ainda pendente

A tabela 4 usa MRR@10, com variantes específicas de IR. Ainda precisamos esclarecer a tradução própria do teste TREC DL 2019 usada pelos autores, o conjunto de passagens candidatas, os julgamentos de relevância e a configuração do avaliador. Usar a mesma métrica com candidatos diferentes não produz uma comparação equivalente.

Detalhes históricos, resultados completos e referências consultadas estão no [estudo de replicação](ESTUDO_REPLICACAO.md).
