# Mapa dos resultados

Esta pasta contém evidências das execuções. Há **11 combinações STS já avaliadas em CUDA** e um controle histórico adicional de **100M / ASSIN2 em CPU**. O controle CPU não é outra célula da tabela do artigo.

## Resumos

| Arquivo | Conteúdo |
| --- | --- |
| `resumo_sts.csv` | Visão conjunta dos três tamanhos: 11 concluídas e 4 pendentes do 900M |
| `resumo_sts_100m.csv` | Cinco avaliações concluídas do 100M |
| `resumo_sts_335m.csv` | Cinco avaliações concluídas do 335M |
| `resumo_sts_900m.csv` | ASSIN2 concluído; outras quatro bases pendentes |
| `comparacao_cpu_cuda.csv` | Métricas, tempos e memória das execuções históricas 100M / ASSIN2 |
| `comparacao_cpu_cuda.json` | Conferências entre essas execuções e limites da comparação de tempos |

Os resumos podem ser regravados ao executar o notebook. A coluna `origem_nesta_rodada` informa se o resultado foi carregado e conferido ou se houve nova inferência. A data `executed_at` no registro original continua sendo a data da avaliação científica.

## Pastas por execução

Os nomes seguem `serafim<TAMANHO>_<BASE>_<DISPOSITIVO>`, com `_cuda` para GPU. Nas execuções em CPU, não existe esse sufixo.

| Pastas | Situação |
| --- | --- |
| `serafim100m_assin2_cuda/`, `serafim100m_assin_ptbr_cuda/`, `serafim100m_assin_ptpt_cuda/`, `serafim100m_stsb_pt_cuda/`, `serafim100m_iris_sts_cuda/` | Cinco bases do 100M |
| As mesmas cinco bases com prefixo `serafim335m_` | Cinco bases do 335M |
| `serafim900m_assin2_cuda/` | Primeira avaliação 900M |
| `serafim100m_assin2/` | Controle histórico em CPU |

## Arquivos dentro de cada pasta

| Arquivo | Como usar |
| --- | --- |
| `comparacao.csv` | Compara referência arredondada do artigo, CSV dos autores e reprodução |
| `predicoes.csv` | Contém um par por linha, seus textos, nota humana e cosseno calculado |
| `execucao.json` | Guarda dispositivo, versões, revisões, configurações, hashes, métricas, tempo e memória |
| `referencia_autores.csv` | Cópia do resultado agregado dos autores no mesmo commit do encoder |
| `similaridade.png` | Gráfico das notas humanas versus similaridade do modelo |

Algumas pastas também têm notebooks e versões históricos. `projeto_cpu.ipynb`, `projeto_assin2.ipynb` e `projeto_assin_ptbr.ipynb` preservam etapas anteriores à consolidação. Seus imports e caminhos podem ser antigos; não são o fluxo de execução atual.

## Ler os números corretamente

- Spearman é correlação, não percentual de classificações corretas.
- Quatro casas iguais não significam que todos os vetores ou cossenos sejam idênticos aos dos autores.
- Uma linha pendente não possui métrica reproduzida; o valor do artigo é apenas referência.
- O tempo de inferência exclui download, carregamento e a segunda avaliação de conferência.
- Memória alocada/reservada pelo PyTorch não representa o uso total da GPU.
- As duas execuções CPU/CUDA históricas usam versões diferentes de PyTorch; sua razão de tempos não é um benchmark controlado apenas do hardware.

## Conferir e preservar

Na raiz do repositório:

```powershell
.\.venv\Scripts\python.exe scripts/validar_resultados.py
```

Esse comando não altera os registros. O modo de consulta do notebook preserva os arquivos originais e regrava apenas notebook e resumos. Uma **nova inferência** sobrescreve a pasta correspondente; preserve a rodada anterior se precisar comparar duas execuções.

Não edite manualmente predições, notas humanas ou métricas para aproximar o artigo. Mudanças de código, ambiente ou protocolo precisam aparecer nos metadados e na documentação da tarefa.
