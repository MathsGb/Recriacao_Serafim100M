# Resultados do artigo e reprodução local

Esta tabela compara a linha STS dos três tamanhos Serafim na tabela 3 do artigo. São onze avaliações locais concluídas e quatro pendentes; não representa a totalidade dos encoders ou a tabela de IR.

Valores do artigo têm quatro casas; os CSVs dos autores e a reprodução são mostrados com dez casas. As diferenças usam os valores completos dos metadados. Os CSVs e JSONs originais mantêm a precisão integral.

## Comparação

| Modelo | Base | Artigo | CSV dos autores | Reprodução | Diferença para os autores |
| --- | --- | ---: | ---: | ---: | ---: |
| Serafim 100M | ASSIN2 | 0,8214 | 0,8213715926 | [0,8213710864](../projeto.ipynb#cell-id=resultado-100m-assin2) | 5.06e-07 |
| Serafim 100M | ASSIN PT-BR | 0,7871 | 0,7870871976 | [0,7870871976](../projeto.ipynb#cell-id=resultado-100m-assin-ptbr) | 0.00e+00 |
| Serafim 100M | ASSIN PT-PT | 0,8119 | 0,8118871090 | [0,8118871090](../projeto.ipynb#cell-id=resultado-100m-assin-ptpt) | 0.00e+00 |
| Serafim 100M | STSb em português | 0,8350 | 0,8350147216 | [0,8350121026](../projeto.ipynb#cell-id=resultado-100m-stsb-pt) | 2.62e-06 |
| Serafim 100M | IRIS-STS | 0,8290 | 0,8290070035 | [0,8290070035](../projeto.ipynb#cell-id=resultado-100m-iris-sts) | 0.00e+00 |
| Serafim 335M | ASSIN2 | 0,8323 | 0,8323475612 | [0,8323470719](../projeto.ipynb#cell-id=resultado-335m-assin2) | 4.89e-07 |
| Serafim 335M | ASSIN PT-BR | 0,7978 | 0,7977713687 | [0,7977719320](../projeto.ipynb#cell-id=resultado-335m-assin-ptbr) | 5.63e-07 |
| Serafim 335M | ASSIN PT-PT | 0,8210 | 0,8210186771 | [0,8210186771](../projeto.ipynb#cell-id=resultado-335m-assin-ptpt) | 0.00e+00 |
| Serafim 335M | STSb em português | 0,8486 | 0,8485618182 | [0,8485613711](../projeto.ipynb#cell-id=resultado-335m-stsb-pt) | 4.47e-07 |
| Serafim 335M | IRIS-STS | 0,8226 | 0,8225747364 | [0,8225747364](../projeto.ipynb#cell-id=resultado-335m-iris-sts) | 0.00e+00 |
| Serafim 900M | ASSIN2 | 0,8267 | 0,8266509159 | [0,8266516662](../projeto.ipynb#cell-id=resultado-900m-assin2) | 7.50e-07 |
| Serafim 900M | ASSIN PT-BR | 0,7883 | — | Pendente | — |
| Serafim 900M | ASSIN PT-PT | 0,8307 | — | Pendente | — |
| Serafim 900M | STSb em português | 0,8570 | — | Pendente | — |
| Serafim 900M | IRIS-STS | 0,8231 | — | Pendente | — |

## Onde está cada resultado no notebook

Os links usam `#cell-id=...`, cujo suporte no JupyterLab é [experimental](https://jupyterlab.readthedocs.io/en/stable/user/urls.html#linking-notebook-sections). Outros visualizadores, incluindo diferentes versões do VS Code, podem abrir apenas o arquivo. A localização independente do visualizador é a posição absoluta da célula e seu ID estável.

**A célula absoluta começa em 1 e inclui Markdown e código. Ela não é o contador `In[N]`.** Se o link não posicionar a tela, abra o notebook e pesquise o ID da tabela: ele está no primeiro comentário da célula de resultado. As saídas dessa célula contêm as métricas e a comparação.

| Modelo / base | Célula absoluta | ID estável da célula de código | Artefato exportado |
| --- | ---: | --- | --- |
| Serafim 100M / ASSIN2 | [6](../projeto.ipynb#cell-id=resultado-100m-assin2) | `resultado-100m-assin2` | [comparacao.csv](../resultados/serafim100m_assin2_cuda/comparacao.csv) |
| Serafim 100M / ASSIN PT-BR | [8](../projeto.ipynb#cell-id=resultado-100m-assin-ptbr) | `resultado-100m-assin-ptbr` | [comparacao.csv](../resultados/serafim100m_assin_ptbr_cuda/comparacao.csv) |
| Serafim 100M / ASSIN PT-PT | [10](../projeto.ipynb#cell-id=resultado-100m-assin-ptpt) | `resultado-100m-assin-ptpt` | [comparacao.csv](../resultados/serafim100m_assin_ptpt_cuda/comparacao.csv) |
| Serafim 100M / STSb em português | [12](../projeto.ipynb#cell-id=resultado-100m-stsb-pt) | `resultado-100m-stsb-pt` | [comparacao.csv](../resultados/serafim100m_stsb_pt_cuda/comparacao.csv) |
| Serafim 100M / IRIS-STS | [14](../projeto.ipynb#cell-id=resultado-100m-iris-sts) | `resultado-100m-iris-sts` | [comparacao.csv](../resultados/serafim100m_iris_sts_cuda/comparacao.csv) |
| Serafim 335M / ASSIN2 | [20](../projeto.ipynb#cell-id=resultado-335m-assin2) | `resultado-335m-assin2` | [comparacao.csv](../resultados/serafim335m_assin2_cuda/comparacao.csv) |
| Serafim 335M / ASSIN PT-BR | [22](../projeto.ipynb#cell-id=resultado-335m-assin-ptbr) | `resultado-335m-assin-ptbr` | [comparacao.csv](../resultados/serafim335m_assin_ptbr_cuda/comparacao.csv) |
| Serafim 335M / ASSIN PT-PT | [24](../projeto.ipynb#cell-id=resultado-335m-assin-ptpt) | `resultado-335m-assin-ptpt` | [comparacao.csv](../resultados/serafim335m_assin_ptpt_cuda/comparacao.csv) |
| Serafim 335M / STSb em português | [26](../projeto.ipynb#cell-id=resultado-335m-stsb-pt) | `resultado-335m-stsb-pt` | [comparacao.csv](../resultados/serafim335m_stsb_pt_cuda/comparacao.csv) |
| Serafim 335M / IRIS-STS | [28](../projeto.ipynb#cell-id=resultado-335m-iris-sts) | `resultado-335m-iris-sts` | [comparacao.csv](../resultados/serafim335m_iris_sts_cuda/comparacao.csv) |
| Serafim 900M / ASSIN2 | [33](../projeto.ipynb#cell-id=resultado-900m-assin2) | `resultado-900m-assin2` | [comparacao.csv](../resultados/serafim900m_assin2_cuda/comparacao.csv) |

As quatro bases 900M ainda sem execução aparecem na célula de resumo `resumo-900m`. Ela mostra a referência do artigo e a pendência, não uma reprodução local.

## Manter a navegação atualizada

O gerador atribui IDs estáveis e grava as posições em [config/notebook_celulas.json](../config/notebook_celulas.json). Ao modificar a estrutura do notebook, execute:

```powershell
.\.venv\Scripts\python.exe scripts/gerar_notebook.py
.\.venv\Scripts\python.exe scripts/executar_notebook.py --somente-resultados
.\.venv\Scripts\python.exe scripts/atualizar_documentacao.py
```

O último comando confere os resultados e o mapa antes de atualizar esta página e a tabela do README. Ele não carrega encoders nem altera métricas ou predições.
