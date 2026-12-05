"""Compara os resultados preservados de CPU e CUDA, sem reexecutar o modelo."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .caminhos import ROOT
RESULTS = ROOT / 'resultados'


def comparar():
    directories = {'cpu': RESULTS / 'serafim100m_assin2',
                   'cuda': RESULTS / 'serafim100m_assin2_cuda'}
    records = {key: json.loads((path / 'execucao.json').read_text(encoding='utf-8'))
               for key, path in directories.items()}
    cpu, gpu = records['cpu'], records['cuda']
    if cpu['revisions'] != gpu['revisions']:
        raise ValueError('As revisões dos modelos ou dados são diferentes.')
    if cpu['dataset']['canonical_data_sha256'] != gpu['dataset']['canonical_data_sha256']:
        raise ValueError('Os dados de avaliação não são idênticos.')
    for field in ['embedding_dimension', 'max_seq_length', 'pooling', 'dtype']:
        if cpu['model'][field] != gpu['model'][field]:
            raise ValueError(f'Configuração diferente: {field}')
    if cpu['metrics']['batch_size'] != gpu['metrics']['batch_size']:
        raise ValueError('Os tamanhos de lote são diferentes.')

    frames = {key: pd.read_csv(path / 'predicoes.csv').sort_values('sentence_pair_id').reset_index(drop=True)
              for key, path in directories.items()}
    text_columns = ['sentence_pair_id', 'premise', 'hypothesis', 'relatedness_score']
    pd.testing.assert_frame_equal(frames['cpu'][text_columns], frames['cuda'][text_columns])
    for device, frame in frames.items():
        if records[device]['hardware_and_versions']['device'] != device:
            raise ValueError(f'Dispositivo inesperado em {device}.')
        recomputed = float(spearmanr(frame['relatedness_score'], frame['cosine_similarity']).statistic)
        if abs(recomputed - records[device]['metrics']['spearman']) > 1e-10:
            raise ValueError(f'A métrica salva não corresponde às predições em {device}.')
    score_difference = np.abs(frames['cpu']['cosine_similarity'] - frames['cuda']['cosine_similarity'])
    comparison = pd.DataFrame([{
        'dispositivo': device,
        'torch': run['hardware_and_versions']['packages']['torch'],
        'spearman': run['metrics']['spearman'],
        'spearman_artigo': run['metrics']['paper_spearman'],
        'coincide_4_casas': run['metrics']['same_at_four_decimals'],
        'inferencia_segundos': run['metrics']['inference_seconds'],
        'pico_memoria_gpu_mib': run['metrics']['peak_gpu_memory_mib'],
    } for device, run in records.items()])
    summary = {
        'n_pairs': len(frames['cpu']),
        'same_revisions_and_data': True,
        'same_model_configuration': True,
        'absolute_spearman_difference_cpu_cuda': abs(cpu['metrics']['spearman'] - gpu['metrics']['spearman']),
        'max_absolute_cosine_difference': float(score_difference.max()),
        'mean_absolute_cosine_difference': float(score_difference.mean()),
        'observed_inference_time_ratio_cpu_over_cuda': cpu['metrics']['inference_seconds'] / gpu['metrics']['inference_seconds'],
        'limitation': ('Comparação de duas execuções únicas com versões diferentes de PyTorch. '
                       'Tempos incluem a primeira inferência, sem aquecimento dedicado, e excluem download, '
                       'carregamento e conferência do avaliador. Não é um benchmark controlado apenas do hardware.'),
    }
    comparison.to_csv(RESULTS / 'comparacao_cpu_cuda.csv', index=False, encoding='utf-8')
    (RESULTS / 'comparacao_cpu_cuda.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return comparison, summary


if __name__ == '__main__':
    table, details = comparar()
    print(table.to_string(index=False))
    print(json.dumps(details, ensure_ascii=False, indent=2))
