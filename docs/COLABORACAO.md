# Orientação para o grupo

## Primeira leitura

1. Leia o [README](../README.md) para entender o estado atual.
2. Execute a validação no perfil de consulta, mesmo sem GPU.
3. Abra o notebook e observe quais resultados são anteriores e quais foram executados na rodada registrada.
4. Leia [METODOLOGIA.md](METODOLOGIA.md) antes de interpretar as métricas.
5. Escolha uma pendência de [PROXIMOS_PASSOS.md](PROXIMOS_PASSOS.md).

Os dados, configurações e resultados devem ser recebidos junto com o código. Apenas `projeto.ipynb` isolado não contém os CSVs necessários para conferência.

## Divisão possível de responsabilidades

| Frente | Entrega verificável |
| --- | --- |
| Execução e ambiente | Configuração, comando utilizado, metadados, uso de GPU e tempo |
| Dados e protocolo | Revisões, divisões, contagens, referência original e adaptações |
| Validação e análise | Conferência independente das métricas, tabelas e divergências |
| Texto e apresentação | Metodologia escrita, discussão, citações e figuras |

Essa é uma sugestão de divisão, sem atribuição de nomes. Um integrante pode executar e outro revisar os artefatos antes de incorporar o resultado ao relatório.

## Onde alterar cada coisa

| Alteração | Local |
| --- | --- |
| Nova combinação de modelo/base, referência ou lote | `src/serafim/configuracoes.py` |
| Carregamento, inferência, métricas e verificações | `src/serafim/avaliacao.py` |
| Pasta de resultados ou localização dos manifests | `src/serafim/caminhos.py` e funções de configuração |
| Argumentos e execução integral do notebook | `scripts/executar_notebook.py` |
| Estrutura das seções do notebook | `scripts/gerar_notebook.py` |
| Commits dos modelos e datasets | `config/revisoes/` |
| Evidência de uma execução | Pasta correspondente em `resultados/` |
| Estado atual e orientação de entrada | `README.md` |
| Pendências e ordem de trabalho | `docs/PROXIMOS_PASSOS.md` |

## Fluxo sugerido com Git

Antes de começar, confira a branch, o estado local e as alterações dos colegas. Use uma branch por tarefa quando o grupo estiver trabalhando com revisão por branches, por exemplo `avaliacao/900m-ptbr` ou `docs/relatorio`.

Uma entrega deve reunir a alteração de código, os manifests necessários, os resultados da execução e sua documentação. Não faça commit de `.venv/`, `.cache/`, pesos baixados ou bytecode. Esses arquivos são locais e já estão ignorados.

Antes de compartilhar:

```powershell
.\.venv\Scripts\python.exe scripts/validar_resultados.py
.\.venv\Scripts\python.exe scripts/executar_notebook.py --somente-resultados
git diff --stat
git status --short
```

Revise os arquivos selecionados para o commit. Evite duas pessoas editando a estrutura de `projeto.ipynb` ao mesmo tempo, pois ele é um JSON com saídas. Para mudanças estruturais, mantenha o gerador atualizado e combine quem vai regenerar o notebook e preencher suas saídas em consulta.

Os notebooks em pastas de resultados são registros históricos. Eles podem conter imports e caminhos de versões antigas do projeto; o ponto de entrada atual é o notebook da raiz.

## Registro de uma nova execução

O `execucao.json` registra automaticamente boa parte das informações. Para a revisão da tarefa, informe também:

- combinação modelo/base e propósito da rodada;
- comando executado e perfil de dependências;
- referência do artigo e valor do CSV dos autores;
- Spearman obtido e diferença observada;
- hashes/revisões conferidos;
- tempo, memória e qualquer erro ou alteração necessária;
- caminhos dos artefatos gerados;
- limitações que afetam a comparação.

Não apague uma divergência nem substitua uma métrica pelo número esperado. Registre o problema e investigue dados, precisão e protocolo. Revisar um resultado divergente também é parte do trabalho científico.

## Preservar resultados e ambientes

Uma nova inferência sobrescreve a pasta da mesma combinação de modelo/base/dispositivo. Se forem necessárias duas rodadas, preserve a primeira antes de executar a segunda e documente a diferença. O controle CPU original é uma execução histórica específica, não uma média de várias medições.

Não atualize silenciosamente os commits em `config/revisoes/` nem regenere os arquivos de versões de outro ambiente para substituir o original. Se o grupo decidir usar outro ambiente, registre sua lista de versões e explique essa condição no relatório.

As referências e os manifests devem continuar compartilháveis: o código usa caminhos relativos à raiz do projeto. Não introduza caminhos pessoais absolutos para modelos ou datasets.

## Decisões que ainda precisam ser acordadas

- O escopo final da disciplina exige apenas avaliações com pesos publicados ou também reconstrução do treinamento?
- Quais tabelas e modelos serão cobertos dentro do prazo?
- Quem revisará cada rodada e quem consolidará o texto final?
- Como serão preservadas rodadas alternativas e adaptações do protocolo de IR?

Essas decisões devem ser registradas quando forem tomadas; não foram presumidas na implementação atual.
