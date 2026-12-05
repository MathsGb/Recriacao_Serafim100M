# Guia de execução

Todos os comandos partem da raiz do repositório. A execução original foi validada em **Windows 11, Python 3.14.6**, com PyTorch 2.11.0 + CUDA 12.8 na RTX 3050 de 6 GB. A documentação usa PowerShell; em Linux/macOS, substitua `.venv\Scripts\python.exe` por `.venv/bin/python`. Os arquivos completos de versões CPU/CUDA registram ambientes Windows e não foram validados em outras plataformas.

## 1. Escolher o perfil

| Arquivo | Uso | GPU necessária? |
| --- | --- | --- |
| `requirements/consulta.txt` | Abrir/executar o notebook em consulta e conferir os CSVs | Não; não instala PyTorch |
| `requirements/lock-cuda.txt` | Repetir o ambiente completo das execuções CUDA | Para inferência com `--device cuda` |
| `requirements/lock-cpu.txt` | Ambiente da primeira avaliação CPU preservada | Não |
| `requirements/base.txt` | Lista das dependências principais sem versões fixas | Depende do PyTorch instalado |

Use os arquivos de versões para reprodução. `base.txt` é uma referência de dependências, não uma garantia de equivalência entre ambientes. Os dois arquivos completos de versões incluem bibliotecas auxiliares presentes na execução original.

Não é necessário ativar o ambiente virtual: os exemplos chamam seu executável diretamente. Isso evita depender da política de execução de scripts do PowerShell.

## 2. Consultar os resultados sem modelos

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/consulta.txt
.\.venv\Scripts\python.exe scripts/validar_resultados.py
.\.venv\Scripts\python.exe scripts/executar_notebook.py --somente-resultados
```

Esse fluxo funciona com os resultados e revisões versionados, sem GPU ou downloads do Hugging Face. A validação confere as onze combinações implementadas e o controle histórico CPU/ASSIN2. O notebook mostra os mesmos resultados com tabelas e gráficos.

O modo de consulta:

- lê `config/revisoes/` e os arquivos originais em `resultados/`;
- recalcula Spearman a partir dos CSVs e confere hashes, contagens e referências;
- regrava as saídas de `projeto.ipynb`, os resumos e a comparação CPU/CUDA;
- não altera `execucao.json`, `predicoes.csv`, `referencia_autores.csv` ou os gráficos originais;
- não importa PyTorch, Transformers, Sentence Transformers ou Datasets para conferir os resultados.

Para validar somente uma combinação:

```powershell
.\.venv\Scripts\python.exe scripts/validar_resultados.py --experiment 900m-assin2
```

Se um arquivo estiver ausente ou inconsistente, o validador retorna erro. Não preencha uma métrica ausente com o valor do artigo; restaure o arquivo original ou faça uma nova execução identificada.

## 3. Repetir inferência na GPU

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/lock-cuda.txt
nvidia-smi
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
.\.venv\Scripts\python.exe scripts/executar_notebook.py --experiment 900m-assin2 --device cuda
```

A última linha do teste de CUDA deve ser `True`. O perfil CUDA contém o índice `https://download.pytorch.org/whl/cu128` e fixa `torch==2.11.0+cu128`. Em caso de indisponibilidade, o comando com `--device cuda` falha; ele não executa silenciosamente em CPU.

`auto` usa CUDA quando disponível e CPU caso contrário. Para um registro que deva comprovar uso de GPU, prefira `--device cuda` e confira `model.device` e `hardware_and_versions.device` no `execucao.json` exportado.

Os modelos são carregados apenas quando têm nova inferência selecionada. As outras seções usam registros anteriores, identificados como `resultado anterior conferido`. Cada encoder é liberado antes de carregar o próximo.

## 4. Repetir inferência na CPU

Para recriar o ambiente original CPU em uma instalação separada ou nova:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/lock-cpu.txt
.\.venv\Scripts\python.exe scripts/executar_notebook.py --experiment assin2 --device cpu
```

O ambiente CUDA completo também pode executar com `--device cpu`. O tempo e a versão do PyTorch devem ser registrados; não compare tempos de ambientes diferentes como se apenas o hardware tivesse mudado.

Repetir o 100M/ASSIN2 em CPU usa a pasta do controle CPU existente e sobrescreve seus artefatos. Preserve a pasta anterior antes de repetir se quiser manter duas rodadas. O notebook histórico original permanece arquivado naquela pasta.

## 5. Opções disponíveis

```powershell
.\.venv\Scripts\python.exe scripts/executar_notebook.py --help
```

| Opção | Efeito |
| --- | --- |
| `--somente-resultados` | Consulta e validação; nenhuma nova inferência |
| `--experiment NOME` | Repete uma combinação implementada |
| `--experiment NOME1 NOME2` | Repete várias combinações selecionadas |
| `--experiment all` | Repete as onze combinações atualmente implementadas |
| `--device cuda` | Exige CUDA para nova inferência |
| `--device cpu` | Executa a inferência no processador |
| `--device auto` | Seleciona o dispositivo disponível; padrão |

Sem `--somente-resultados`, o experimento padrão é `900m-assin2`. Para apenas ler resultados, informe o modo de consulta explicitamente.

Exemplos:

```powershell
.\.venv\Scripts\python.exe scripts/executar_notebook.py --experiment assin2 --device cuda
.\.venv\Scripts\python.exe scripts/executar_notebook.py --experiment 335m-assin-ptbr 335m-iris-sts --device cuda
.\.venv\Scripts\python.exe scripts/executar_notebook.py --experiment all --device cuda
```

O modo `all` repete as cinco bases do 100M, as cinco do 335M e somente ASSIN2 do 900M. Ele não inclui as quatro bases ainda não implementadas para o 900M, os outros encoders ou IR.

## 6. Usar o notebook no VS Code

1. Abra a pasta do repositório, não apenas uma subpasta.
2. Abra `projeto.ipynb` e selecione o kernel `.venv/Scripts/python.exe`.
3. Para consulta, mantenha `SOMENTE_RESULTADOS = True` na primeira célula de código.
4. Para inferência, defina `SOMENTE_RESULTADOS = False` e escolha uma lista, por exemplo `EXECUTAR = ['900m-assin2']`.
5. Execute desde o início após trocar ambiente ou código, para não misturar variáveis de kernels antigos.

O notebook encontra `src/` a partir da pasta do projeto e não exige instalação de um pacote local. O runner também define o diretório de execução corretamente. Os módulos usam `caminhos.py` para localizar o repositório, evitando caminhos pessoais absolutos no código.

## 7. Saídas e revisões

Uma execução selecionada grava na pasta correspondente a modelo/base/dispositivo. Veja [o mapa dos resultados](../resultados/README.md). CUDA usa o sufixo `_cuda`; CPU não usa esse sufixo.

As revisões estão em `config/revisoes/`. Uma repetição usa os mesmos commits. Não substitua os manifests por `main` para resolver uma diferença de resultado: isso alteraria a condição experimental.

A primeira inferência baixa os pesos públicos e dados necessários para `.cache/`. Não é exigido token para os repositórios públicos utilizados. Bibliotecas podem preparar caches das outras divisões de um dataset; apenas `split='test'` entra na avaliação.

## 8. Manutenção do notebook

`scripts/gerar_notebook.py` contém a estrutura do notebook. Seu uso é de manutenção:

```powershell
.\.venv\Scripts\python.exe scripts/gerar_notebook.py
.\.venv\Scripts\python.exe scripts/executar_notebook.py --somente-resultados
.\.venv\Scripts\python.exe scripts/atualizar_documentacao.py
```

O primeiro comando recria `projeto.ipynb` **sem saídas**, substituindo sua estrutura. Alterações manuais de estrutura feitas apenas no notebook serão perdidas ao regenerá-lo; mantenha a estrutura correspondente no gerador. Para executar avaliações ou ler resultados, use o runner, sem regenerar o notebook.

O gerador mantém IDs semânticos nas células de resultado e atualiza `config/notebook_celulas.json`. O terceiro comando confere esse mapa e os resultados antes de atualizar a tabela do README e `docs/RESULTADOS.md`. A numeração absoluta das células inclui Markdown; ela difere de `In[N]`. Consulte [o mapa de resultados](RESULTADOS.md) para links, IDs pesquisáveis e CSVs.

## 9. Problemas comuns

| Sintoma | Verificação |
| --- | --- |
| `ModuleNotFoundError` | Confirme o executável `.venv` e instale o perfil adequado; o perfil de consulta não inclui bibliotecas de inferência |
| `torch.cuda.is_available()` é `False` | Confira `nvidia-smi`, o perfil instalado e se o kernel é o mesmo Python do terminal |
| Arquivo de resultado ou revisão ausente | Receba as pastas versionadas do grupo; não use apenas o notebook isolado |
| Hash ou Spearman inconsistente | Preserve o erro e confira o arquivo no Git antes de repetir a execução |
| Falta de memória CUDA | Feche outros processos que usam GPU e registre o contexto; qualquer mudança de lote deve ficar na configuração e no registro da nova rodada |
| Um resultado aparece como anterior | Isso significa que seus arquivos foram conferidos, não que o modelo foi executado agora |
| Avisos locais de Jupyter sobre event loop/TCP | Confira o código de saída, as células e os arquivos gerados; esses avisos apareceram nas execuções Windows que concluíram normalmente |

