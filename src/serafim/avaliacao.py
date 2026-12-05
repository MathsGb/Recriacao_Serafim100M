"""Reprodução das avaliações STS dos encoders Serafim (tabela 3)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .caminhos import ROOT, CACHE, REVISOES
# Manter downloads e arquivos temporários de bibliotecas no projeto.
os.environ.setdefault('HF_HOME', str(CACHE / 'huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
os.environ.setdefault('MPLCONFIGDIR', str(CACHE / 'matplotlib'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

from .configuracoes import (MODEL_ID, MODEL_335M_ID, MODEL_900M_ID,
                            MODEL_DIMENSIONS, EXPERIMENTS)
EXPERIMENT = os.environ.get('SERAFIM_EXPERIMENT', 'assin2')
if EXPERIMENT not in EXPERIMENTS:
    raise ValueError(f'Experimento desconhecido: {EXPERIMENT}')
REQUESTED_DEVICE = os.environ.get('SERAFIM_DEVICE', 'auto')
if REQUESTED_DEVICE not in {'auto', 'cpu', 'cuda'}:
    raise ValueError('SERAFIM_DEVICE deve ser auto, cpu ou cuda.')
DEVICE = REQUESTED_DEVICE


def configuracao(experiment=None, device=None):
    """Configuração explícita por base; permite avaliar várias no mesmo kernel."""
    name = experiment or EXPERIMENT
    if name not in EXPERIMENTS:
        raise ValueError(f'Experimento desconhecido: {name}')
    cfg = dict(EXPERIMENTS[name])
    cfg.setdefault('model_id', MODEL_ID)
    cfg.setdefault('model_label', 'Serafim 100M')
    cfg['name'] = name
    cfg['lock'] = REVISOES / cfg['lock_file']
    selected_device = device or DEVICE
    # Em consulta, os registros CUDA já produzidos são preferidos; não há inferência.
    if selected_device == 'auto':
        selected_device = 'cuda'
    if selected_device not in {'cpu', 'cuda'}:
        raise ValueError('Dispositivo de saída deve ser cpu ou cuda.')
    cfg['output'] = ROOT / 'resultados' / (cfg['output_name'] + ('_cuda' if selected_device == 'cuda' else ''))
    return cfg


def resultado_disponivel(experiment):
    return any((configuracao(experiment, device=device)['output'] / 'execucao.json').exists()
               for device in ['cuda', 'cpu'])


def ambiente():
    import psutil
    import torch

    global DEVICE
    DEVICE = ('cuda' if torch.cuda.is_available() else 'cpu') if REQUESTED_DEVICE == 'auto' else REQUESTED_DEVICE
    if DEVICE == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA solicitado, mas indisponível. Use --device cpu ou --somente-resultados.')

    torch.manual_seed(42)
    torch.set_num_threads(min(8, psutil.cpu_count(logical=False) or 4))
    if DEVICE == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    packages = ['torch', 'sentence-transformers', 'transformers', 'datasets',
                'huggingface-hub', 'numpy', 'scipy', 'pandas', 'nbclient']
    return {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'ram_gib': round(psutil.virtual_memory().total / 2**30, 2),
        'torch_threads': torch.get_num_threads(),
        'device': DEVICE,
        'requested_device': REQUESTED_DEVICE,
        'gpu': torch.cuda.get_device_name(0) if DEVICE == 'cuda' else None,
        'gpu_total_memory_mib': (torch.cuda.get_device_properties(0).total_memory / 2**20
                                 if DEVICE == 'cuda' else None),
        'gpu_compute_capability': list(torch.cuda.get_device_capability(0)) if DEVICE == 'cuda' else None,
        'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32 if DEVICE == 'cuda' else None,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32 if DEVICE == 'cuda' else None,
        'cuda_runtime': torch.version.cuda,
        'seed': 42,
        'packages': {p: importlib.metadata.version(p) for p in packages},
    }


def revisoes(experiment=None):
    """Resolver main só na primeira execução; reutilizar os commits registrados."""
    cfg = configuracao(experiment)
    lock = cfg['lock']
    if lock.exists():
        pinned = json.loads(lock.read_text(encoding='utf-8'))
        if pinned['model_id'] != cfg['model_id'] or pinned['dataset_id'] != cfg['dataset_id']:
            raise ValueError(f'Os IDs em {lock.name} não correspondem ao experimento.')
        if pinned.get('dataset_config') != cfg['dataset_config']:
            raise ValueError(f'A configuração em {lock.name} não corresponde ao experimento.')
        return pinned
    from huggingface_hub import HfApi

    api = HfApi()
    if cfg['model_id'] in {MODEL_335M_ID, MODEL_900M_ID}:
        # Reutilizar o mesmo teste já fixado no experimento 100M desta base.
        source = revisoes(cfg['data_experiment'])
        family = '335m' if cfg['model_id'] == MODEL_335M_ID else '900m'
        model_lock = REVISOES / f'revisoes_modelo_{family}.json'
        if model_lock.exists():
            model_pinned = json.loads(model_lock.read_text(encoding='utf-8'))
        else:
            model_pinned = {'model_id': cfg['model_id'],
                            'model_revision': api.model_info(cfg['model_id'], token=False).sha}
            model_lock.write_text(json.dumps(model_pinned, indent=2) + '\n', encoding='utf-8')
        if model_pinned['model_id'] != cfg['model_id']:
            raise ValueError(f'Manifesto do modelo {family} incompatível.')
        pinned = dict(source)
        pinned.update(model_pinned)
        lock.write_text(json.dumps(pinned, indent=2) + '\n', encoding='utf-8')
        return pinned
    baseline_path = REVISOES / 'revisoes.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf-8')) if baseline_path.exists() else None
    if baseline is not None and baseline['model_id'] != MODEL_ID:
        raise ValueError('O encoder de referência não corresponde ao modelo deste experimento.')
    # As variantes do ASSIN devem usar a mesma revisão do repositório.
    sibling = REVISOES / 'revisoes_assin_ptbr.json'
    assin_revision = None
    if cfg['dataset_id'] == 'nilc-nlp/assin' and sibling.exists():
        sibling_pinned = json.loads(sibling.read_text(encoding='utf-8'))
        if sibling_pinned['dataset_id'] != cfg['dataset_id']:
            raise ValueError('Repositório ASSIN de referência incompatível.')
        assin_revision = sibling_pinned['dataset_revision']
    pinned = {
        'model_id': MODEL_ID,
        'model_revision': baseline['model_revision'] if baseline else api.model_info(MODEL_ID, token=False).sha,
        'dataset_id': cfg['dataset_id'],
        'dataset_config': cfg['dataset_config'],
        'dataset_revision': assin_revision or api.dataset_info(cfg['dataset_id'], token=False).sha,
    }
    lock.write_text(json.dumps(pinned, indent=2) + '\n', encoding='utf-8')
    return pinned


def carregar_teste(pinned, experiment=None):
    import numpy as np
    from datasets import load_dataset

    cfg = configuracao(experiment)
    if pinned['dataset_id'] != cfg['dataset_id'] or pinned.get('dataset_config') != cfg['dataset_config']:
        raise ValueError('Revisões e configuração da base não correspondem.')
    test = load_dataset(
        cfg['dataset_id'], name=cfg['dataset_config'], revision=pinned['dataset_revision'], split='test',
        cache_dir=str(CACHE / 'datasets'), token=False,
    )
    frame = test.to_pandas()
    source_columns = frame.columns.tolist()
    rename_columns = cfg.get('rename_columns', {})
    frame = frame.rename(columns=rename_columns)
    generated_ids = 'sentence_pair_id' not in frame.columns
    if generated_ids:
        # Identificador auditável da posição original; não altera ou filtra pares.
        frame.insert(0, 'sentence_pair_id', np.arange(1, len(frame) + 1, dtype=np.int64))
    required = ['sentence_pair_id', 'premise', 'hypothesis', 'relatedness_score']
    if not set(required).issubset(frame.columns):
        raise ValueError(f'Colunas inesperadas: {frame.columns.tolist()}')
    expected = cfg['expected_test_pairs']
    if len(frame) != expected:
        raise ValueError(f'Esperados {expected} pares no teste {cfg["label"]}; recebidos {len(frame)}.')
    if frame[required].isna().any().any() or not frame['sentence_pair_id'].is_unique:
        raise ValueError('O teste contém campos ausentes ou IDs repetidos.')
    for column in ['premise', 'hypothesis']:
        if not frame[column].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f'Texto inválido em {column}.')
    labels = frame['relatedness_score'].to_numpy(dtype=np.float64)
    score_min, score_max = cfg.get('score_range', [1, 5])
    if not np.isfinite(labels).all() or not ((labels >= score_min) & (labels <= score_max)).all():
        raise ValueError(f'Notas inválidas; esperado intervalo [{score_min}, {score_max}].')
    # Hash da representação canônica, preservando a ordem e os textos originais.
    canonical = frame[required].to_json(orient='records', force_ascii=False,
                                         double_precision=15)
    details = {
        'config': cfg['dataset_config'],
        'split': 'test', 'n_pairs': len(frame),
        'fingerprint': test._fingerprint,
        'canonical_data_sha256': hashlib.sha256(canonical.encode('utf-8')).hexdigest(),
        'columns': required,
        'source_columns': source_columns,
        'column_mapping': rename_columns,
        'id_policy': 'Posição original no teste, começando em 1.' if generated_ids else 'ID original da base.',
        'score_dtype': str(frame['relatedness_score'].dtype),
        'score_range': [score_min, score_max],
        'score_min': float(labels.min()), 'score_max': float(labels.max()),
        'text_preprocessing': 'Nenhum; textos originais, sem remoção ou amostragem.',
    }
    return frame, details


def carregar_modelo(pinned, device):
    import torch
    from sentence_transformers import SentenceTransformer

    model_id = pinned['model_id']
    if model_id not in MODEL_DIMENSIONS:
        raise ValueError(f'Encoder não configurado: {model_id}')
    model = SentenceTransformer(
        model_id, revision=pinned['model_revision'], device=device,
        cache_folder=str(CACHE / 'models'), token=False, trust_remote_code=False,
    )
    model.float()
    model.eval()
    if model.device.type != device:
        raise RuntimeError(f'Modelo carregado em {model.device}, esperado {device}.')
    dim = model.get_embedding_dimension()
    if dim != MODEL_DIMENSIONS[model_id] or model.max_seq_length != 128:
        raise ValueError(f'Configuração difere do esperado: dim={dim}, max={model.max_seq_length}.')
    pooling = model[1].get_config_dict()
    if pooling.get('pooling_mode') != 'mean':
        raise ValueError('Checkpoint não utiliza mean pooling.')
    config = {
        'model_id': model_id,
        'model_revision': pinned['model_revision'],
        'embedding_dimension': dim,
        'max_seq_length': model.max_seq_length,
        'pooling': pooling,
        'dtype': str(next(model.parameters()).dtype),
        'device': str(model.device),
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'architecture': str(model),
        'default_prompt_name': model.default_prompt_name,
        'prompts': model.prompts,
    }
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError('Avaliação deve utilizar float32.')
    return model, config


def avaliar(model, frame, batch_size=32, experiment=None):
    import numpy as np
    import torch
    from scipy.stats import pearsonr, spearmanr
    from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator

    cfg = configuracao(experiment)
    left = frame['premise'].tolist()
    right = frame['hypothesis'].tolist()
    labels = frame['relatedness_score'].to_numpy(dtype=np.float64)
    is_cuda = model.device.type == 'cuda'
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    # Cada frase é codificada de forma independente, como no artigo.
    emb_left = model.encode(left, batch_size=batch_size, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=True)
    emb_right = model.encode(right, batch_size=batch_size, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=True)
    if is_cuda:
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - started
    cosine = np.einsum('ij,ij->i', emb_left, emb_right)
    if not np.isfinite(cosine).all() or np.any(np.abs(cosine) > 1.00001):
        raise ValueError('Similaridades inválidas.')
    rho = float(spearmanr(labels, cosine).statistic)
    pearson = float(pearsonr(labels, cosine).statistic)

    # Verificação independente pelo avaliador oficial da biblioteca.
    # Não é uma segunda busca por configurações: os mesmos dados e modelo são usados.
    evaluator = EmbeddingSimilarityEvaluator(
        left, right, labels.tolist(), batch_size=batch_size,
        name=f'{cfg["name"]}-test', main_similarity='cosine',
        show_progress_bar=True, write_csv=False,
    )
    official = {k: float(v) for k, v in evaluator(model).items()}
    official_rho = next(v for k, v in official.items() if k.endswith('spearman_cosine'))
    if abs(rho - official_rho) > 1e-5:
        raise ValueError(f'Divergência entre cálculo manual ({rho}) e avaliador ({official_rho}).')
    predictions = frame.copy()
    predictions['cosine_similarity'] = cosine
    metrics = {
        'spearman': rho, 'pearson': pearson,
        'paper_spearman': cfg['paper_spearman'],
        'absolute_difference_paper': abs(rho - cfg['paper_spearman']),
        'same_at_four_decimals': round(rho, 4) == cfg['paper_spearman'],
        'batch_size': batch_size, 'inference_seconds': inference_seconds,
        'peak_gpu_memory_mib': (torch.cuda.max_memory_allocated() / 2**20
                                if is_cuda else None),
        'peak_gpu_reserved_mib': (torch.cuda.max_memory_reserved() / 2**20
                                 if is_cuda else None),
        'official_evaluator': official,
        'official_manual_absolute_difference': abs(rho - official_rho),
    }
    return predictions, metrics


def salvar(predictions, metrics, hardware, pinned, data_details, model_config, experiment=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    from huggingface_hub import hf_hub_download

    cfg = configuracao(experiment)
    output = cfg['output']
    output.mkdir(parents=True, exist_ok=True)
    original_path = hf_hub_download(
        cfg['model_id'], cfg['original_csv'], revision=pinned['model_revision'],
        cache_dir=str(CACHE / 'models'), token=False,
    )
    original_bytes = Path(original_path).read_bytes()
    (output / 'referencia_autores.csv').write_bytes(original_bytes)
    original = pd.read_csv(original_path)
    author_rho = float(original.iloc[-1]['cosine_spearman'])
    metrics['authors_csv_spearman'] = author_rho
    metrics['absolute_difference_authors_csv'] = abs(metrics['spearman'] - author_rho)
    pd.DataFrame([{
        'modelo': cfg['model_id'], 'base': cfg['dataset_id'], 'configuracao': cfg['dataset_config'], 'split': 'test',
        'n_pares': len(predictions), 'spearman_artigo': cfg['paper_spearman'],
        'spearman_csv_autores': author_rho, 'spearman_reproduzido': metrics['spearman'],
        'diferenca_absoluta_artigo': metrics['absolute_difference_paper'],
        'diferenca_absoluta_csv_autores': metrics['absolute_difference_authors_csv'],
    }]).to_csv(output / 'comparacao.csv', index=False, encoding='utf-8')
    predictions.to_csv(output / 'predicoes.csv', index=False, encoding='utf-8')
    metadata = {
        'experiment': cfg['name'],
        'executed_at': datetime.now(ZoneInfo('America/Sao_Paulo')).isoformat(),
        'scope': 'Avaliação dos pesos publicados; sem treinamento ou ajuste no teste.',
        'hardware_and_versions': hardware, 'revisions': pinned,
        'dataset': data_details, 'model': model_config, 'metrics': metrics,
        'authors_csv_sha256': hashlib.sha256(original_bytes).hexdigest(),
        'sources': {
            'paper': 'https://arxiv.org/abs/2407.19527',
            'model': f'https://huggingface.co/{cfg["model_id"]}/tree/{pinned["model_revision"]}',
            'dataset': f'https://huggingface.co/datasets/{cfg["dataset_id"]}/tree/{pinned["dataset_revision"]}',
        },
    }
    (output / 'execucao.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(predictions['relatedness_score'], predictions['cosine_similarity'],
               s=8, alpha=0.2)
    score_min, score_max = cfg.get('score_range', [1, 5])
    ax.set(xlabel=f'Similaridade humana ({score_min}–{score_max})', ylabel='Similaridade de cosseno',
           title=f'{cfg["model_label"]} / {cfg["label"]} — Spearman = {metrics["spearman"]:.6f}')
    fig.tight_layout()
    fig.savefig(output / 'similaridade.png', dpi=160)
    plt.close(fig)
    return pd.read_csv(output / 'comparacao.csv')


def conferir_resultado(experiment, device=None):
    """Confere um resultado existente, sem importar PyTorch, baixar dados ou pesos."""
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    cfg = configuracao(experiment, device=device or 'cuda')
    if device is None and not (cfg['output'] / 'execucao.json').exists():
        cfg = configuracao(experiment, device='cpu')
    if not cfg['lock'].exists():
        raise FileNotFoundError(f'Revisão local ausente: {cfg["lock"]}')
    pinned = json.loads(cfg['lock'].read_text(encoding='utf-8'))
    if (pinned['model_id'] != cfg['model_id'] or pinned['dataset_id'] != cfg['dataset_id']
            or pinned.get('dataset_config') != cfg['dataset_config']):
        raise ValueError(f'Manifesto não corresponde à configuração: {experiment}')
    path = cfg['output'] / 'execucao.json'
    if not path.exists():
        raise FileNotFoundError(f'Base {experiment} ainda sem resultado. Selecione-a para execução.')
    record = json.loads(path.read_text(encoding='utf-8'))
    if record['revisions'] != pinned:
        raise ValueError(f'Revisões do resultado salvo não correspondem: {experiment}')
    if record['dataset'].get('config') != cfg['dataset_config']:
        raise ValueError(f'Variante do resultado salvo não corresponde: {experiment}')
    recorded_device = record['hardware_and_versions']['device']
    if device is not None and recorded_device != device:
        raise ValueError(f'Dispositivo do resultado salvo não corresponde: {experiment}')
    model_data = record['model']
    if 'device' in model_data and model_data['device'].split(':')[0] != recorded_device:
        raise ValueError(f'Dispositivo do encoder difere do registro de hardware: {experiment}')
    if (model_data['embedding_dimension'] != MODEL_DIMENSIONS[cfg['model_id']]
            or model_data['max_seq_length'] != 128 or model_data['dtype'] != 'torch.float32'
            or model_data['pooling'].get('pooling_mode') != 'mean'):
        raise ValueError(f'Configuração do modelo inesperada: {experiment}')
    reference_experiment = {MODEL_ID: 'assin2', MODEL_335M_ID: '335m-assin2',
                            MODEL_900M_ID: '900m-assin2'}[cfg['model_id']]
    reference_lock = configuracao(reference_experiment)['lock']
    reference_pinned = json.loads(reference_lock.read_text(encoding='utf-8'))
    if record['revisions']['model_revision'] != reference_pinned['model_revision']:
        raise ValueError('As bases não utilizam o mesmo checkpoint.')
    predictions = pd.read_csv(cfg['output'] / 'predicoes.csv', float_precision='round_trip')
    if len(predictions) != cfg['expected_test_pairs'] or not predictions['sentence_pair_id'].is_unique:
        raise ValueError(f'Contagem ou IDs inválidos: {experiment}')
    canonical_frame = predictions[record['dataset']['columns']].copy()
    # Restaurar o dtype original: NILC/STSb usam float32, IRIS usa float64.
    score_dtype = record['dataset'].get('score_dtype', 'float32')
    canonical_frame['relatedness_score'] = canonical_frame['relatedness_score'].astype(score_dtype)
    canonical = canonical_frame.to_json(orient='records', force_ascii=False, double_precision=15)
    if hashlib.sha256(canonical.encode('utf-8')).hexdigest() != record['dataset']['canonical_data_sha256']:
        raise ValueError(f'Hash dos dados diferente: {experiment}')
    if not np.isfinite(predictions['cosine_similarity']).all():
        raise ValueError('Similaridades inválidas no arquivo exportado.')
    rho = float(spearmanr(predictions['relatedness_score'], predictions['cosine_similarity']).statistic)
    if abs(rho - record['metrics']['spearman']) > 1e-10:
        raise ValueError(f'Spearman salvo não corresponde às predições: {experiment}')
    metrics = record['metrics']
    if metrics['paper_spearman'] != cfg['paper_spearman']:
        raise ValueError('Referência do artigo não corresponde à configuração.')
    if (round(rho, 4) == cfg['paper_spearman']) != bool(metrics['same_at_four_decimals']):
        raise ValueError('Indicador de arredondamento inconsistente.')
    original_csv = cfg['output'] / 'referencia_autores.csv'
    if hashlib.sha256(original_csv.read_bytes()).hexdigest() != record['authors_csv_sha256']:
        raise ValueError('CSV de referência dos autores alterado.')
    authors_rho = float(pd.read_csv(original_csv).iloc[-1]['cosine_spearman'])
    if abs(authors_rho - metrics['authors_csv_spearman']) > 1e-12:
        raise ValueError('Referência dos autores não corresponde ao registro.')
    record['notebook_mode'] = 'resultado anterior conferido'
    record['notebook_output'] = str(cfg['output'].relative_to(ROOT))
    return record


def executar_ou_carregar(experiment, model, model_config, hardware, executar=False):
    """Executa apenas a combinação selecionada e confere os arquivos exportados."""
    if model is None:
        if executar:
            raise ValueError('Modelo ausente para nova inferência.')
        return conferir_resultado(experiment)
    cfg = configuracao(experiment)
    pinned = revisoes(experiment)
    if (model_config.get('model_id') != pinned['model_id']
            or model_config.get('model_revision') != pinned['model_revision']):
        raise ValueError('O encoder carregado não corresponde ao experimento selecionado.')
    if executar:
        frame, details = carregar_teste(pinned, experiment)
        predictions, metrics = avaliar(model, frame, batch_size=cfg.get('inference_batch_size', 32),
                                       experiment=experiment)
        salvar(predictions, metrics, hardware, pinned, details, model_config, experiment)
    record = conferir_resultado(experiment, device=hardware['device'] if executar else None)
    for key in ['embedding_dimension', 'max_seq_length', 'pooling', 'dtype']:
        if record['model'][key] != model_config[key]:
            raise ValueError(f'Configuração {key} diferente no registro salvo: {experiment}')
    record['notebook_mode'] = 'executado nesta rodada' if executar else 'resultado anterior conferido'
    return record
