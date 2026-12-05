"""Executa o notebook com o Python do ambiente atual e preserva suas saídas."""

import os
import sys
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from serafim.configuracoes import EXPERIMENTS

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
parser.add_argument('--somente-resultados', action='store_true',
                    help='Confere e exibe os arquivos salvos, sem baixar pesos ou carregar modelos.')
parser.add_argument('--experiment', nargs='+',
                    choices=list(EXPERIMENTS) + ['all'],
                    default=['900m-assin2'],
                    help='Bases a executar; as outras são exibidas a partir dos resultados salvos.')
args = parser.parse_args()
os.environ['SERAFIM_DEVICE'] = 'auto' if args.somente_resultados else args.device
os.environ['SERAFIM_RESULTS_ONLY'] = '1' if args.somente_resultados else '0'
if args.somente_resultados:
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
if 'all' in args.experiment and len(args.experiment) != 1:
    parser.error('Use all sozinho ou selecione as bases individualmente.')
os.environ['SERAFIM_RUN_EXPERIMENT'] = json.dumps(args.experiment)
os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT / '.cache' / 'jupyter' / 'runtime')
os.environ['IPYTHONDIR'] = str(ROOT / '.cache' / 'ipython')
os.environ['MPLCONFIGDIR'] = str(ROOT / '.cache' / 'matplotlib')
for name in ['JUPYTER_RUNTIME_DIR', 'IPYTHONDIR', 'MPLCONFIGDIR']:
    Path(os.environ[name]).mkdir(parents=True, exist_ok=True)

kernel_dir = ROOT / '.cache' / 'jupyter' / 'kernels' / 'serafim'
kernel_dir.mkdir(parents=True, exist_ok=True)
(kernel_dir / 'kernel.json').write_text(json.dumps({
    'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
    'display_name': 'Python (Serafim)', 'language': 'python',
}), encoding='utf-8')
manager = KernelSpecManager(kernel_dirs=[str(kernel_dir.parent)])
notebook_path = ROOT / 'projeto.ipynb'
notebook = nbformat.read(notebook_path, as_version=4)
nbformat.validate(notebook)
client = NotebookClient(notebook, timeout=1800, kernel_name='serafim',
                        resources={'metadata': {'path': str(ROOT)}},
                        on_cell_executed=lambda cell_index, **kwargs: print(
                            f'Célula {cell_index + 1} executada.', flush=True))
client.km = client.create_kernel_manager()
client.km.kernel_spec_manager = manager
try:
    client.execute()
finally:
    nbformat.write(notebook, notebook_path)
print('Notebook executado e salvo:', notebook_path)
