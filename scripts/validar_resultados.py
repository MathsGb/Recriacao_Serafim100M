"""Valida os resultados existentes sem inferência, GPU ou acesso ao Hugging Face."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from serafim.avaliacao import conferir_resultado
from serafim.configuracoes import EXPERIMENTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', nargs='+', choices=list(EXPERIMENTS),
                        help='Sem esta opção, confere todas as combinações implementadas.')
    args = parser.parse_args()
    selected = args.experiment or list(EXPERIMENTS)
    failed = []
    records = {}
    for experiment in selected:
        try:
            record = conferir_resultado(experiment)
            records[experiment] = record
            data_reference = EXPERIMENTS[experiment].get('data_experiment')
            if data_reference:
                source = records.get(data_reference) or conferir_resultado(data_reference)
                if (record['revisions']['dataset_revision'] != source['revisions']['dataset_revision']
                        or record['dataset']['canonical_data_sha256'] != source['dataset']['canonical_data_sha256']):
                    raise ValueError('Os dados diferem da referência 100M da mesma base.')
            print(f"OK {experiment}: {record['dataset']['n_pairs']} pares; "
                  f"Spearman={record['metrics']['spearman']:.10f}")
        except (ValueError, FileNotFoundError, KeyError) as error:
            failed.append(experiment)
            print(f'ERRO {experiment}: {error}', file=sys.stderr)
    # O controle em CPU preservado é uma segunda execução, não outra célula do artigo.
    if args.experiment is None:
        try:
            conferir_resultado('assin2', device='cpu')
            print('OK controle CPU / ASSIN2')
        except (ValueError, FileNotFoundError, KeyError) as error:
            failed.append('controle-cpu')
            print(f'ERRO controle CPU: {error}', file=sys.stderr)
    if failed:
        raise SystemExit(1)
    print(f'Conferidas {len(selected)} avaliações STS. Nenhum modelo foi carregado.')


if __name__ == '__main__':
    main()
