# Reorganização para trabalho em grupo

Em 26/10/2026, após concluir onze avaliações STS, o projeto foi reorganizado antes de avançar para novas bases. Nenhuma nova avaliação científica foi produzida nessa reorganização.

## Mudanças de localização

| Local anterior | Local atual |
| --- | --- |
| `avaliacao.py` | `src/serafim/avaliacao.py` |
| Configurações no início de `avaliacao.py` | `src/serafim/configuracoes.py` |
| `comparar_dispositivos.py` | `src/serafim/comparar_dispositivos.py` |
| `executar_notebook.py` | `scripts/executar_notebook.py` |
| `.cache/consolidar_notebook.py` | `scripts/gerar_notebook.py`, promovido a ferramenta de manutenção versionada |
| `revisoes*.json` na raiz | `config/revisoes/`, mantendo nomes e conteúdos |
| `requirements.txt` | `requirements/base.txt` |
| `requirements-lock.txt` | `requirements/lock-cuda.txt`, sem alterar versões |
| Lista CPU preservada nos resultados | Cópia adicional em `requirements/lock-cpu.txt` |
| `ESTUDO_REPLICACAO.md` | `docs/ESTUDO_REPLICACAO.md` |
| README cronológico anterior | `docs/historico/README_ANTES_DA_ORGANIZACAO.md` |

`projeto.ipynb`, `pdf/` e os diretórios dos resultados permaneceram em suas localizações. Os notebooks históricos dentro dos resultados não tiveram seus imports antigos reescritos, para preservar o registro da época.

## Mudanças de funcionamento

- Consulta e validação dos arquivos existentes foram separadas da inferência.
- `--somente-resultados` executa o notebook sem carregar encoders ou baixar pesos/dados.
- `scripts/validar_resultados.py` confere métricas e hashes sem PyTorch, GPU ou rede.
- Ao selecionar inferência, apenas os encoders selecionados são carregados; os demais resultados são lidos dos artefatos existentes.
- Caminhos foram centralizados e não dependem da pasta atual do terminal.
- As revisões passaram a ser lidas de `config/revisoes/`.
- O Explorer do VS Code oculta caches, ambiente virtual e bytecode; os arquivos continuam no disco.

Os scripts pontuais antigos de inspeção/edição de notebooks foram preservados em `.cache/historico/scripts/`. Eles são temporários, não versionados e não fazem parte dos comandos atuais do grupo.

Os arquivos originais de cada execução foram comparados com hashes capturados antes da migração. A consulta pode atualizar notebook e resumos, mas não deve alterar os registros científicos originais.

## Verificações realizadas

- Validadas as onze avaliações CUDA e o controle histórico CPU/ASSIN2, incluindo métricas recalculadas e equivalência dos testes entre tamanhos.
- Executado o notebook completo em consulta: dezenove células de código concluídas sem erro.
- Confirmado, em processo novo, que a consulta das onze avaliações não importa PyTorch, Transformers, Sentence Transformers, Datasets ou Hugging Face.
- Realizado um teste técnico offline de inferência CPU com 16 pares do ASSIN2, sem exportar ou sobrescrever resultados. Esse teste verifica o código reorganizado e não é contabilizado como nova avaliação científica completa.
- Conferidos hashes de todos os artefatos anteriores: registros de execução, predições, referências, gráficos e notebooks históricos permaneceram intactos. Apenas dois resumos CSV mudaram para identificar os resultados como anteriores conferidos.
- Conferidos compilação dos módulos, ajuda dos comandos e links locais da documentação.

O README anterior contém caminhos e orientações da estrutura antiga. Para comandos atuais, use o [README da raiz](../../README.md) e o [guia de execução](../EXECUCAO.md).
