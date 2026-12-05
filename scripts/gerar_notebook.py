"""Recria a estrutura de projeto.ipynb sem saídas; não executa avaliações."""
import argparse
import json
import re
from pathlib import Path
import nbformat as nbf

parser = argparse.ArgumentParser(description=__doc__)
parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
md('''# Reprodução das avaliações STS — família Serafim

Este é o notebook principal do projeto. Ele reúne as avaliações dos **checkpoints STS finais publicados**, separadas por tamanho e base da tabela 3, com resultados comparáveis aos do [artigo](https://arxiv.org/abs/2407.19527).

## Treinamento sequencial no artigo e avaliação neste trabalho

Na seção 3, o artigo descreve: **encoder base → CT em texto sem rótulos → GISTEmbed em NLI → CoSENT ou AnglE em STS → GISTEmbed em IR**. O checkpoint STS é obtido ao final da terceira etapa; a quarta produz a variante IR. CoSENT e AnglE são alternativas treinadas separadamente, com seleção pela validação.

Na terceira etapa, as divisões de treino das bases STS são **combinadas**. O artigo não descreve treinar primeiro em ASSIN2, depois em ASSIN PT-BR e depois em ASSIN PT-PT.

Aqui avaliamos os pesos STS já publicados, sem atualizar parâmetros entre bases. Portanto, a ordem das avaliações não constitui treinamento sequencial. Esta entrega reproduz as avaliações dos checkpoints; não reconstrói o treinamento que gerou os pesos.

### Fluxo de treinamento descrito no artigo

| Etapa | Entrada e método | Épocas descritas | Saída |
| --- | --- | --- | --- |
| Base | Encoder já pré-treinado: Albertina ou BERTimbau | Pré-treinamento não refeito neste trabalho | Encoder base |
| 1 | Texto OPUS em português, com Contrastive Tension | 1 | Adaptação inicial |
| 2 | NLI convertido em triplas, com GISTEmbed e modelo guia | 10 | Encoder refinado com NLI |
| 3 | Treinos STS combinados: CoSENT e AnglE em alternativas separadas | 20 por alternativa | Melhor checkpoint pela validação: Serafim STS |
| 4 | Triplas mMARCO, com GISTEmbed | 1 | Variante Serafim IR |

O checkpoint STS publicado é o ponto de entrada das avaliações deste notebook. Nenhuma das quatro etapas de treinamento foi executada aqui.

## Execução por etapas

A configuração abaixo escolhe quais combinações de modelo e base executar agora. As outras seções carregam os resultados anteriores, conferindo revisões, dados e métricas. Para repetir as onze combinações implementadas (100M e 335M nas cinco bases, 900M apenas no ASSIN2), selecione `all`. Cada encoder é carregado uma vez por grupo e liberado antes de carregar o seguinte. Os artefatos permanecem separados por tamanho e base.

**O padrão ao abrir este notebook é somente consultar resultados.** Esse modo confere os CSVs, sem baixar pesos, usar GPU ou realizar nova inferência. Para nova avaliação, use o comando de inferência abaixo ou defina `SOMENTE_RESULTADOS = False` na célula de configuração.

Consulta dos resultados salvos:

```powershell
.\\.venv\\Scripts\\python.exe scripts/executar_notebook.py --somente-resultados
```

```powershell
.\\.venv\\Scripts\\python.exe scripts/executar_notebook.py --experiment 900m-assin2 --device cuda
```

ASSIN2 tem 2.448 pares de teste na distribuição NILC; ASSIN tem 2.000 em cada variante; STSb em português tem 1.379; IRIS-STS tem 556. Diferenças em relação às aproximações do PDF ficam registradas. Não há amostragem, limpeza de texto, treinamento ou seleção de parâmetros no teste.

STSb usa `sentence1`, `sentence2`, `similarity_score`; IRIS usa `sentence1`, `sentence2`, `relatedness_score`. Esses campos são renomeados para a interface comum, sem alterar textos ou notas. Nas bases sem ID, registramos a posição original do par no teste. A escala original de STSb e IRIS é mantida em 0–5; os rótulos float64 do IRIS são preservados.'''),
code('''import os
import json
import sys
from pathlib import Path
import pandas as pd
from IPython.display import display, Image
project_root = next((p for p in [Path.cwd(), *Path.cwd().parents]
                     if (p / 'src' / 'serafim').is_dir()), None)
if project_root is None:
    raise RuntimeError('Abra o notebook dentro da pasta do repositório.')
sys.path.insert(0, str(project_root / 'src'))
from serafim.avaliacao import (ROOT, EXPERIMENTS, ambiente, configuracao, revisoes,
                       carregar_modelo, executar_ou_carregar, resultado_disponivel)

SOMENTE_RESULTADOS = os.environ.get('SERAFIM_RESULTS_ONLY', '1') == '1'
# Escolha uma ou mais combinações; use ["all"] para repetir as onze implementadas.
EXECUTAR = json.loads(os.environ.get('SERAFIM_RUN_EXPERIMENT', '["900m-assin2"]'))
BASES = ['assin2', 'assin-ptbr', 'assin-ptpt', 'stsb-pt', 'iris-sts']
BASES_335M = ['335m-' + base for base in BASES]
assert isinstance(EXECUTAR, list) and EXECUTAR
assert set(EXECUTAR) <= set(BASES + BASES_335M + ['900m-assin2', 'all'])
assert 'all' not in EXECUTAR or len(EXECUTAR) == 1
if SOMENTE_RESULTADOS:
    hardware = None
    print('Modo consulta: conferir os arquivos salvos, sem carregar modelos.')
else:
    hardware = ambiente()
    print('Executar agora:', EXECUTAR)
    print(json.dumps(hardware, indent=2, ensure_ascii=False))'''),
md('''## Serafim 100M — checkpoint e avaliações anteriores

Carregamos a revisão do Serafim 100M já fixada no primeiro experimento. Mantemos float32, mean pooling, dimensão 768, limite de 128 tokens e lote de 32. O modelo permanece em modo de avaliação.'''),
code('''executar_100m = not SOMENTE_RESULTADOS and ('all' in EXECUTAR or any(b in EXECUTAR for b in BASES))
if not executar_100m:
    model, model_config = None, None
    print('100M: conferência dos resultados existentes; nenhum modelo carregado.')
else:
    model_pinned = revisoes('assin2')
    model, model_config = carregar_modelo(model_pinned, hardware['device'])
    print('Revisão do encoder:', model_pinned['model_revision'])
    print(json.dumps(model_config, indent=2, ensure_ascii=False))
resultados = {}'''),
]
for key, label, reference in [
    ('assin2', 'ASSIN2', '0,8214'),
    ('assin-ptbr', 'ASSIN PT-BR', '0,7871'),
    ('assin-ptpt', 'ASSIN PT-PT', '0,8119'),
    ('stsb-pt', 'STSb em português', '0,8350'),
    ('iris-sts', 'IRIS-STS', '0,8290'),
]:
    nb.cells.append(md(f'''## {label}

Referência do Serafim 100M na tabela 3: **Spearman = {reference}**. A seção indica se houve nova inferência nesta rodada ou se o resultado anterior foi carregado e conferido. Cada base usa apenas sua divisão de teste; variantes do ASSIN são selecionadas explicitamente.'''))
    nb.cells.append(code(f'''base = {key!r}
registro = executar_ou_carregar(
    base, model, model_config, hardware,
    executar=not SOMENTE_RESULTADOS and (base in EXECUTAR or 'all' in EXECUTAR),
)
resultados[base] = registro
print(registro['notebook_mode'])
print(json.dumps({{'revisoes': registro['revisions'], 'dados': registro['dataset'],
                  'metricas': registro['metrics']}}, indent=2, ensure_ascii=False))
output = ROOT / registro['notebook_output']
display(pd.read_csv(output / 'comparacao.csv').T)
display(Image(filename=str(output / 'similaridade.png')))'''))
nb.cells.extend([
md('''## Tabela consolidada

As métricas são conferidas a partir dos CSVs de predições, inclusive nos resultados reaproveitados. A coluna de origem distingue os registros anteriores da execução atual. Tempos referem-se às execuções registradas e excluem carregamento, download e a segunda avaliação de conferência. O resumo é exportado para `resultados/resumo_sts_100m.csv`.

O resumo reúne as cinco avaliações STS do modelo 100M. A avaliação do 335M aparece no grupo seguinte; os resultados e o modelo não são misturados.'''),
code('''linhas = []
for base in BASES:
    r = resultados[base]
    m = r['metrics']
    linhas.append({
        'base': EXPERIMENTS[base]['label'], 'pares_teste': r['dataset']['n_pairs'],
        'spearman_artigo': m['paper_spearman'],
        'spearman_autores': m['authors_csv_spearman'],
        'spearman_reproduzido': m['spearman'],
        'diferenca_absoluta_artigo': m['absolute_difference_paper'],
        'coincide_4_casas': m['same_at_four_decimals'],
        'inferencia_segundos': m['inference_seconds'],
        'executado_em': r['executed_at'], 'origem_nesta_rodada': r['notebook_mode'],
    })
resumo = pd.DataFrame(linhas)
resumo.to_csv(ROOT / 'resultados' / 'resumo_sts_100m.csv', index=False)
display(resumo)'''),
])
nb.cells.extend([
md('''## Serafim 335M — checkpoint próprio, mesmos testes

Este é outro encoder final publicado, não uma continuação do treinamento do 100M. Sua revisão é fixada separadamente; cada base reutiliza o mesmo commit dos dados já avaliado no 100M. O 335M tem embeddings de **1.024 dimensões**, com mean pooling e limite de 128 tokens. Mantemos float32, lote de 32 e TF32 desabilitado.

Resultados ainda não executados aparecem como pendentes. A seleção inicial é ASSIN2, cuja referência do artigo é **0,8323**. Após essa validação, as outras quatro bases podem ser selecionadas sem refazer os resultados anteriores.'''),
code('''import gc

# Liberar o primeiro encoder antes de carregar o segundo na mesma GPU.
del model
gc.collect()
executar_335m = not SOMENTE_RESULTADOS and ('all' in EXECUTAR or any(b in EXECUTAR for b in BASES_335M))
if not executar_335m:
    model_335m, config_335m = None, None
    print('335M: conferência dos registros existentes.')
else:
    import torch
    if hardware['device'] == 'cuda':
        torch.cuda.empty_cache()
    model_335m_pinned = revisoes('335m-assin2')
    model_335m, config_335m = carregar_modelo(model_335m_pinned, hardware['device'])
    print(json.dumps(config_335m, indent=2, ensure_ascii=False))
resultados_335m = {}'''),
])
for key, label, reference in [
    ('335m-assin2', 'ASSIN2', '0,8323'),
    ('335m-assin-ptbr', 'ASSIN PT-BR', '0,7978'),
    ('335m-assin-ptpt', 'ASSIN PT-PT', '0,8210'),
    ('335m-stsb-pt', 'STSb em português', '0,8486'),
    ('335m-iris-sts', 'IRIS-STS', '0,8226'),
]:
    nb.cells.append(md(f'''### Serafim 335M / {label}

Referência na tabela 3: **Spearman = {reference}**. O resultado é calculado apenas se esta combinação estiver selecionada.'''))
    nb.cells.append(code(f'''base = {key!r}
executar_agora = not SOMENTE_RESULTADOS and (base in EXECUTAR or 'all' in EXECUTAR)
if executar_agora or resultado_disponivel(base):
    registro = executar_ou_carregar(base, model_335m, config_335m, hardware, executar=executar_agora)
    resultados_335m[base] = registro
    print(registro['notebook_mode'])
    print(json.dumps({{'revisoes': registro['revisions'], 'dados': registro['dataset'],
                      'metricas': registro['metrics']}}, indent=2, ensure_ascii=False))
    output = ROOT / registro['notebook_output']
    display(pd.read_csv(output / 'comparacao.csv').T)
    display(Image(filename=str(output / 'similaridade.png')))
else:
    resultados_335m[base] = None
    print('Pendente: esta combinação ainda não foi executada.')'''))
nb.cells.extend([
md('''## Resumo do 335M e comparação entre tamanhos

As linhas pendentes não têm métricas imputadas. A comparação entre tamanhos usa os mesmos testes; tempos e memória correspondem às execuções registradas e não constituem um benchmark controlado.'''),
code('''linhas_335m = []
for base in BASES_335M:
    r = resultados_335m[base]
    linha = {'modelo': 'Serafim 335M', 'base': EXPERIMENTS[base]['label'],
             'spearman_artigo': EXPERIMENTS[base]['paper_spearman'],
             'status': 'concluído' if r else 'pendente'}
    if r:
        m = r['metrics']
        linha.update({'pares_teste': r['dataset']['n_pairs'],
                      'spearman_autores': m['authors_csv_spearman'],
                      'spearman_reproduzido': m['spearman'],
                      'coincide_4_casas': m['same_at_four_decimals'],
                      'inferencia_segundos': m['inference_seconds'],
                      'origem_nesta_rodada': r['notebook_mode']})
    linhas_335m.append(linha)
resumo_335m = pd.DataFrame(linhas_335m)
resumo_335m.to_csv(ROOT / 'resultados' / 'resumo_sts_335m.csv', index=False)
resumo_100m = resumo.assign(modelo='Serafim 100M', status='concluído')
resumo_conjunto = pd.concat([resumo_100m, resumo_335m], ignore_index=True)
resumo_conjunto.to_csv(ROOT / 'resultados' / 'resumo_sts.csv', index=False)
display(resumo_conjunto[['modelo', 'base', 'status', 'spearman_artigo', 'spearman_reproduzido']])'''),
md('''## Serafim 900M — primeira avaliação no ASSIN2

Nesta etapa executamos apenas ASSIN2, sem repetir a inferência dos modelos menores. Os pesos 900M usam DeBERTa e produzem embeddings de 1.536 dimensões. A revisão do teste é a mesma utilizada nos outros tamanhos. Mantemos float32, mean pooling e o limite publicado de 128 tokens; o lote de inferência é **8**, escolhido por memória antes de observar a métrica. TF32 permanece desabilitado.

Referência da tabela 3: **0,8267**. O CSV dos autores registra **0,8266509159141969**, próximo do limite de arredondamento. Registramos o valor obtido e sua diferença sem ajustar configurações para forçar concordância.

As outras quatro bases do 900M permanecem pendentes. Os tempos medidos excluem download, carregamento e a avaliação adicional de conferência.'''),
code('''del model_335m
gc.collect()
executar_900m = not SOMENTE_RESULTADOS and ('all' in EXECUTAR or '900m-assin2' in EXECUTAR)
if not executar_900m:
    model_900m, config_900m = None, None
    print('900M: conferência do registro ASSIN2 existente.')
else:
    import torch
    if hardware['device'] == 'cuda':
        torch.cuda.empty_cache()
    model_900m_pinned = revisoes('900m-assin2')
    model_900m, config_900m = carregar_modelo(model_900m_pinned, hardware['device'])
    print(json.dumps(config_900m, indent=2, ensure_ascii=False))'''),
code('''base_900m = '900m-assin2'
registro_900m = executar_ou_carregar(
    base_900m, model_900m, config_900m, hardware,
    executar=not SOMENTE_RESULTADOS and (base_900m in EXECUTAR or 'all' in EXECUTAR),
)
print(registro_900m['notebook_mode'])
print(json.dumps({'revisoes': registro_900m['revisions'], 'dados': registro_900m['dataset'],
                  'metricas': registro_900m['metrics']}, indent=2, ensure_ascii=False))
output = ROOT / registro_900m['notebook_output']
display(pd.read_csv(output / 'comparacao.csv').T)
display(Image(filename=str(output / 'similaridade.png')))'''),
md('''## Resumo dos três tamanhos

Este resumo inclui dez avaliações já concluídas dos modelos menores e a primeira avaliação 900M. As quatro combinações 900M não executadas aparecem como pendentes, sem métricas imputadas. A comparação de tempos é descritiva, pois inclui diferentes arquiteturas, tamanhos e lotes.'''),
code('''m = registro_900m['metrics']
linhas_900m = [{
    'modelo': 'Serafim 900M', 'base': 'ASSIN2', 'status': 'concluído',
    'pares_teste': registro_900m['dataset']['n_pairs'], 'spearman_artigo': m['paper_spearman'],
    'spearman_autores': m['authors_csv_spearman'], 'spearman_reproduzido': m['spearman'],
    'coincide_4_casas': m['same_at_four_decimals'], 'inferencia_segundos': m['inference_seconds'],
    'origem_nesta_rodada': registro_900m['notebook_mode'],
}]
for label, reference in [('ASSIN PT-BR', 0.7883), ('ASSIN PT-PT', 0.8307),
                          ('STSb em português', 0.8570), ('IRIS-STS', 0.8231)]:
    linhas_900m.append({'modelo': 'Serafim 900M', 'base': label,
                        'spearman_artigo': reference, 'status': 'pendente'})
resumo_900m = pd.DataFrame(linhas_900m)
resumo_900m.to_csv(ROOT / 'resultados' / 'resumo_sts_900m.csv', index=False)
resumo_conjunto = pd.concat([resumo_100m, resumo_335m, resumo_900m], ignore_index=True)
resumo_conjunto.to_csv(ROOT / 'resultados' / 'resumo_sts.csv', index=False)
display(resumo_conjunto[['modelo', 'base', 'status', 'spearman_artigo', 'spearman_reproduzido']])'''),
md('''## Validação anterior CPU × CUDA

Esta comparação reutiliza os registros do ASSIN2 e não realiza nova inferência. As versões de PyTorch diferem entre as duas execuções; os tempos são descritivos.'''),
code('''if SOMENTE_RESULTADOS or hardware['device'] == 'cuda':
    from serafim.comparar_dispositivos import comparar
    comparacao_dispositivos, detalhes = comparar()
    display(comparacao_dispositivos)
    print(json.dumps(detalhes, indent=2, ensure_ascii=False))'''),
])
nb.metadata = {'kernelspec': {'display_name': 'Python (.venv)', 'language': 'python', 'name': 'python3'},
               'language_info': {'name': 'python'}}
# IDs semânticos estáveis: a navegação não depende do contador In[N] do kernel.
cell_map = {'notebook': 'projeto.ipynb',
            'numeracao': 'Posição absoluta, começando em 1; inclui Markdown e código.',
            'resultados': {}, 'resumos': {}}
for position, cell in enumerate(nb.cells, 1):
    cell.id = f'celula-{position:03d}'
    if cell.cell_type != 'code':
        continue
    match = re.match(r"base\s*=\s*['\"]([^'\"]+)['\"]", cell.source)
    experiment = match.group(1) if match else None
    if cell.source.startswith("base_900m = '900m-assin2'"):
        experiment = '900m-assin2'
    if experiment:
        identifier = 'resultado-' + (experiment if experiment.startswith(('335m-', '900m-')) else '100m-' + experiment)
        cell.id = identifier
        cell.source = f'# ID do resultado: {identifier}\n' + cell.source
        cell_map['resultados'][experiment] = {'cell_id': identifier, 'numero_celula': position}
    else:
        summary = None
        if cell.source.startswith('linhas = []'):
            summary = '100m'
        elif cell.source.startswith('linhas_335m = []'):
            summary = '335m'
        elif cell.source.startswith("m = registro_900m['metrics']"):
            summary = '900m'
        if summary:
            cell.id = 'resumo-' + summary
            cell.source = f'# ID do resumo: {cell.id}\n' + cell.source
            cell_map['resumos'][summary] = {'cell_id': cell.id, 'numero_celula': position}
nb.cells[0].id = 'metodologia-e-fluxo'
nbf.validate(nb)
nbf.write(nb, ROOT / 'projeto.ipynb')
(ROOT / 'config' / 'notebook_celulas.json').write_text(
    json.dumps(cell_map, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print('Estrutura do notebook recriada. Execute o modo de consulta para preencher as saídas.')
