"""Atualiza a comparação artigo/reprodução e os links às células do notebook."""
import json
import re
import sys
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from serafim.avaliacao import conferir_resultado
from serafim.configuracoes import EXPERIMENTS, MODEL_ID, MODEL_335M_ID, MODEL_900M_ID


def number(value, decimals=10):
    return f'{value:.{decimals}f}'.replace('.', ',')


def update():
    mapping = json.loads((ROOT / 'config' / 'notebook_celulas.json').read_text(encoding='utf-8'))
    notebook = nbformat.read(ROOT / 'projeto.ipynb', as_version=4)
    nbformat.validate(notebook)
    for group in ['resultados', 'resumos']:
        for entry in mapping[group].values():
            cell = notebook.cells[entry['numero_celula'] - 1]
            if cell.cell_type != 'code' or cell.id != entry['cell_id']:
                raise ValueError('Mapa de células desatualizado; regenere o notebook e seu mapa.')

    rows = pd.read_csv(ROOT / 'resultados' / 'resumo_sts.csv')
    names = {MODEL_ID: 'Serafim 100M', MODEL_335M_ID: 'Serafim 335M', MODEL_900M_ID: 'Serafim 900M'}
    lookup = {(names[cfg.get('model_id', MODEL_ID)], cfg['label']): key
              for key, cfg in EXPERIMENTS.items()}
    table = ['| Modelo | Base | Artigo | Reprodução local | Célula |',
             '| --- | --- | ---: | --- | --- |']
    detail = ['| Modelo | Base | Artigo | CSV dos autores | Reprodução | Diferença para os autores |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    locations = ['| Modelo / base | Célula absoluta | ID estável da célula de código | Artefato exportado |',
                 '| --- | ---: | --- | --- |']
    for _, row in rows.iterrows():
        model, label, paper = row['modelo'], row['base'], float(row['spearman_artigo'])
        if row['status'] == 'concluído':
            key = lookup[(model, label)]
            record = conferir_resultado(key)
            metrics = record['metrics']
            if abs(metrics['spearman'] - float(row['spearman_reproduzido'])) > 1e-12:
                raise ValueError(f'Resumo não corresponde ao registro: {key}')
            if paper != metrics['paper_spearman']:
                raise ValueError(f'Referência não corresponde ao registro: {key}')
            entry = mapping['resultados'][key]
            identifier, position = entry['cell_id'], entry['numero_celula']
            link = f'projeto.ipynb#cell-id={identifier}'
            table.append(f'| {model} | {label} | {number(paper,4)} | '
                         f'[{number(metrics["spearman"])}]({link}) | {position} (código) |')
            detail.append(f'| {model} | {label} | {number(paper,4)} | '
                          f'{number(metrics["authors_csv_spearman"])} | '
                          f'[{number(metrics["spearman"])}](../{link}) | '
                          f'{metrics["absolute_difference_authors_csv"]:.2e} |')
            artifact = (Path(record['notebook_output']) / 'comparacao.csv').as_posix()
            locations.append(f'| {model} / {label} | [{position}](../{link}) | '
                             f'`{identifier}` | [comparacao.csv](../{artifact}) |')
        else:
            entry = mapping['resumos']['900m']
            link = f'projeto.ipynb#cell-id={entry["cell_id"]}'
            table.append(f'| {model} | {label} | {number(paper,4)} | Pendente | '
                         f'[Resumo: {entry["numero_celula"]}]({link}) |')
            detail.append(f'| {model} | {label} | {number(paper,4)} | — | Pendente | — |')

    table_text = '<!-- RESULTADOS:INICIO -->\n' + '\n'.join(table) + '\n<!-- RESULTADOS:FIM -->'
    readme_path = ROOT / 'README.md'
    readme = readme_path.read_text(encoding='utf-8')
    if '<!-- RESULTADOS:INICIO -->' in readme:
        readme = re.sub(r'<!-- RESULTADOS:INICIO -->.*?<!-- RESULTADOS:FIM -->',
                        lambda _: table_text, readme, flags=re.S)
    else:
        start = readme.index('| Base de teste |')
        end = readme.index('\n\nOs números são', start)
        readme = readme[:start] + table_text + readme[end:]
    readme_path.write_text(readme, encoding='utf-8')

    document = '''# Resultados do artigo e reprodução local

Esta tabela compara a linha STS dos três tamanhos Serafim na tabela 3 do artigo. São onze avaliações locais concluídas e quatro pendentes; não representa a totalidade dos encoders ou a tabela de IR.

Valores do artigo têm quatro casas; os CSVs dos autores e a reprodução são mostrados com dez casas. As diferenças usam os valores completos dos metadados. Os CSVs e JSONs originais mantêm a precisão integral.

## Comparação

'''+ '\n'.join(detail) + '''

## Onde está cada resultado no notebook

Os links usam `#cell-id=...`, cujo suporte no JupyterLab é [experimental](https://jupyterlab.readthedocs.io/en/stable/user/urls.html#linking-notebook-sections). Outros visualizadores, incluindo diferentes versões do VS Code, podem abrir apenas o arquivo. A localização independente do visualizador é a posição absoluta da célula e seu ID estável.

**A célula absoluta começa em 1 e inclui Markdown e código. Ela não é o contador `In[N]`.** Se o link não posicionar a tela, abra o notebook e pesquise o ID da tabela: ele está no primeiro comentário da célula de resultado. As saídas dessa célula contêm as métricas e a comparação.

'''+ '\n'.join(locations) + '''

As quatro bases 900M ainda sem execução aparecem na célula de resumo `resumo-900m`. Ela mostra a referência do artigo e a pendência, não uma reprodução local.

## Manter a navegação atualizada

O gerador atribui IDs estáveis e grava as posições em [config/notebook_celulas.json](../config/notebook_celulas.json). Ao modificar a estrutura do notebook, execute:

```powershell
.\\.venv\\Scripts\\python.exe scripts/gerar_notebook.py
.\\.venv\\Scripts\\python.exe scripts/executar_notebook.py --somente-resultados
.\\.venv\\Scripts\\python.exe scripts/atualizar_documentacao.py
```

O último comando confere os resultados e o mapa antes de atualizar esta página e a tabela do README. Ele não carrega encoders nem altera métricas ou predições.
'''
    (ROOT / 'docs' / 'RESULTADOS.md').write_text(document, encoding='utf-8')
    print('Comparação artigo/reprodução e links de células atualizados: 11 resultados e 4 pendências.')


if __name__ == '__main__':
    update()
