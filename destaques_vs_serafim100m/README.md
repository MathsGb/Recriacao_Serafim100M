# Destaques — Onde Nossa Replicação Superou o Serafim 100M Original

Este diretório reúne de forma objetiva os cenários específicos em que o nosso pipeline treinado do zero a partir do `neuralmind/bert-base-portuguese-cased` (100M) em uma **RTX 3050 6 GB** superou o **Serafim 100M original** publicado pelos autores.

> **Crédito e transparência científica:** todo o método, arquitetura de 4 estágios e benchmarks avaliados são de autoria de **Luís Gomes, António Branco, João Silva, João Rodrigues e Rodrigo Santos** (*PORTULAN CLARIN*, artigo [`arXiv:2407.19527`](https://arxiv.org/abs/2407.19527)). Nossa replicação confirma a solidez do método original e reporta abaixo tanto as superações pontuais quanto o contexto de escala em que ocorreram.

---

## 1. Superação Absoluta em STS — `ASSIN PT-BR` (2.000 pares de teste)

No conjunto de teste oficial de `nilc-nlp/assin` (variante `ptbr`, 2.000 pares, métrica **Spearman** com similaridade de cosseno), tanto o nosso modelo final STS (`Estágios 1 → 2 → 3`) quanto o modelo após especialização IR (`Estágios 1 → 2 → 3 → 4`) superaram o resultado publicado na Tabela 3 do artigo para o **Serafim 100M**:

| Modelo | Base de Teste | Spearman | Diferença vs. Serafim 100M Oficial |
| :--- | :---: | ---: | ---: |
| Serafim 100M Oficial *(Artigo, Tab. 3)* | `ASSIN PT-BR` | 0,7871 | — |
| **Nosso Estágios `1 → 2 → 3` (`CoSENT`, 16 ép.)** | `ASSIN PT-BR` | **0,7896** | **+0,0025** |
| **Nosso Estágios `1 → 2 → 3 → 4` (`IR`, mMARCO)** | `ASSIN PT-BR` | **0,7899** | **+0,0028** |

**Por que isso ocorreu?**
* O Estágio 2 foi treinado sobre triplas NLI do **PLUE** (`MNLI` + `SNLI` em português brasileiro) utilizando `CachedGISTEmbedLoss` (`batch_size=64`) guiado pelo nosso checkpoint intermediário do Estágio 3. Isso fortaleceu de maneira particular as representações semânticas em **PT-BR**, elevando `ASSIN PT-BR` acima do original (e reduzindo pela metade o gap em `ASSIN2` frente ao Estágio 3 isolado: `0,8114 → 0,8162`).
* Mesmo após o Estágio 4 (`mMARCO PT`), o modelo preservou integralmente esse ganho no `ASSIN PT-BR` (`0,7899`).
* *Contexto nas demais bases STS:* nas outras 4 bases (`ASSIN2`, `ASSIN PT-PT`, `STSb-PT`, `IRIS-STS`), o Serafim 100M oficial permanece à frente por uma margem pequena; na média das 5 bases, nosso `1 → 2 → 3` obteve **`0,8097`** contra `0,8169` do original (`-0,0072`).

---

## 2. Superação por Orçamento Equivalente de Passos — Estágio 4 IR (`mMARCO-PT dev.small`, 50.000 passagens)

No Estágio 4 (Recuperação de Informação com `GISTEmbedLoss` no mMARCO PT), o modelo oficial (`PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir`) foi treinado por **`361.643` passos** (~40M de pares), atingindo `MRR@10 = 0,7912` no nosso benchmark de 50.000 passagens (`0,7793` no CSV oficial dos autores).

Entretanto, ao comparar **no mesmo patamar de passos de atualização (~1.800 passos)** contra o log oficial publicado pelos autores (`eval/Information-Retrieval_evaluation_mmarco-pt-dev-small_results.csv`), nosso treino com `CachedGISTEmbedLoss` (`batch=128`, `lr=2e-5`) superou a curva inicial oficial em todas as métricas IR:

| Modelo (Marco de ~1.800 passos) | Passos | MRR@10 | NDCG@10 | Recall@10 | Accuracy@1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Serafim 100M IR Oficial *(CSV oficial, 1ª avaliação)* | 1.809 | 0,5461 | 0,5807 | 0,7045 | 0,4696 |
| **Nosso Estágio 4 (`1 → 2 → 3 → 4`, 120k pares)** | **1.876** | **0,5949** | **0,6283** | **0,7474** | **0,5191** |
| **Diferença no marco equivalente** | — | **+0,0488** | **+0,0476** | **+0,0429** | **+0,0495** |

*Nota metodológica:* a comparação acima é por **eficiência em orçamento equivalente de passos** (~1.800 passos) em corpus de 50.000 passagens (`dev.small`). No resultado final absoluto após 1 época completa sobre toda a base (~361k passos), o Serafim 100M IR oficial alcança `MRR@10 = 0,7912` contra `0,5948` do nosso recorte local de `120.000` pares.

---

## Arquivos nesta Pasta

* [`comparativo_superacoes.csv`](comparativo_superacoes.csv): tabela estruturada em CSV com todos os valores acima para uso direto em gráficos, tabelas do artigo e apresentação.

Para o relatório completo de todas as bases e estágios (`1 → 2 → 3 → 4`), consulte [`../docs/PROGRESSAO_TREINAMENTO.md`](../docs/PROGRESSAO_TREINAMENTO.md).
