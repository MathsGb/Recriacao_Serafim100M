"""Utilidades compartilhadas para os scripts de treinamento (Estágios 1, 2 e 3)."""
from __future__ import annotations

import csv
import gc
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / '.cache'
os.environ.setdefault('HF_HOME', str(CACHE_DIR / 'huggingface'))
os.environ.setdefault('HF_DATASETS_CACHE', str(CACHE_DIR / 'datasets'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import psutil
import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer, models
from sentence_transformers.sentence_transformer.evaluation import (
    EmbeddingSimilarityEvaluator,
    SimilarityFunction,
)

from serafim.configuracoes import EXPERIMENTS

STS_BASES = ['assin2', 'assin-ptbr', 'assin-ptpt', 'stsb-pt', 'iris-sts']
DEFAULT_BASE_MODEL = 'neuralmind/bert-base-portuguese-cased'

BERTIMBAU_BASE_SPEARMAN = {
    'assin2': 0.6145,
    'assin-ptbr': 0.6442,
    'assin-ptpt': 0.5968,
    'stsb-pt': 0.5388,
    'iris-sts': 0.6869,
}

STS_VARIANTES = {
    'assin2': 'PT-BR',
    'assin-ptbr': 'PT-BR',
    'assin-ptpt': 'PT-PT',
    'stsb-pt': 'PT-PT',
    'iris-sts': 'PT-PT',
}


def configurar_ambiente() -> None:
    """Configura cache local do Hugging Face dentro do projeto."""
    os.environ.setdefault('HF_HOME', str(CACHE_DIR / 'huggingface'))
    os.environ.setdefault('HF_DATASETS_CACHE', str(CACHE_DIR / 'datasets'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def log_hardware(etapa: str = '') -> None:
    """Exibe status atual de GPU e RAM livre."""
    vm = psutil.virtual_memory()
    prefix = f'[Hardware{(" - " + etapa) if etapa else ""}]'
    if torch.cuda.is_available():
        vram_alloc = torch.cuda.memory_allocated() / (1024**2)
        vram_peak = torch.cuda.max_memory_allocated() / (1024**2)
        print(
            f'{prefix} GPU: {torch.cuda.get_device_name(0)} | '
            f'VRAM alocada={vram_alloc:.1f} MiB (pico={vram_peak:.1f} MiB) | '
            f'RAM livre={vm.available / 1024**3:.2f}/{vm.total / 1024**3:.2f} GB'
        )
    else:
        print(f'{prefix} CPU | RAM livre={vm.available / 1024**3:.2f}/{vm.total / 1024**3:.2f} GB')


def _normalizar_split_sts(ds: Dataset, cfg: dict) -> Dataset:
    rename_map = cfg.get('rename_columns', {})
    for origem, destino in rename_map.items():
        if origem in ds.column_names and destino not in ds.column_names:
            ds = ds.rename_column(origem, destino)

    s_min, s_max = cfg.get('score_range', [1, 5])
    escala = float(s_max - s_min)

    def _converter(batch):
        scores = [(float(v) - float(s_min)) / escala for v in batch['relatedness_score']]
        return {
            'sentence1': [str(t) for t in batch['premise']],
            'sentence2': [str(t) for t in batch['hypothesis']],
            'score': scores,
        }

    return ds.map(
        _converter,
        batched=True,
        remove_columns=ds.column_names,
        desc=f"Normalizando {cfg['label']}",
    )


def carregar_bases_sts(seed: int = 42) -> tuple[Dataset, Dataset, dict[str, Dataset]]:
    """Carrega e normaliza treino, validação combinada e testes das 5 bases STS."""
    treinos = []
    validacoes = []
    testes: dict[str, Dataset] = {}

    for nome in STS_BASES:
        cfg = EXPERIMENTS[nome]
        ds_dict = load_dataset(cfg['dataset_id'], cfg['dataset_config'])

        train_split = _normalizar_split_sts(ds_dict['train'], cfg)
        val_key = 'validation' if 'validation' in ds_dict else 'dev'
        val_split = _normalizar_split_sts(ds_dict[val_key], cfg)
        test_split = _normalizar_split_sts(ds_dict['test'], cfg)

        treinos.append(train_split)
        validacoes.append(val_split)
        testes[nome] = test_split
        print(
            f"[Dados STS] {cfg['label']:<18} | train={len(train_split):5d} | "
            f"val={len(val_split):4d} | test={len(test_split):4d}"
        )

    treino_combinado = concatenate_datasets(treinos).shuffle(seed=seed)
    val_combinada = concatenate_datasets(validacoes)
    print(
        f"[Dados STS] COMBINADO          | train={len(treino_combinado):5d} | "
        f"val={len(val_combinada):4d}"
    )
    return treino_combinado, val_combinada, testes


def construir_ou_carregar_encoder(base_model: str, max_seq_length: int) -> SentenceTransformer:
    """Carrega um checkpoint SentenceTransformer existente ou cria Transformer + Mean Pooling."""
    caminho = Path(base_model)
    if caminho.exists() and (caminho / 'modules.json').exists():
        print(f'[Modelo] Carregando SentenceTransformer existente de: {caminho}')
        model = SentenceTransformer(str(caminho))
        model.max_seq_length = max_seq_length
        return model

    print(f'[Modelo] Construindo Transformer + Mean Pooling a partir de: {base_model}')
    word_embedding = models.Transformer(base_model, max_seq_length=max_seq_length)
    pooling = models.Pooling(
        word_embedding.get_word_embedding_dimension(),
        pooling_mode_mean_tokens=True,
        pooling_mode_cls_token=False,
        pooling_mode_max_tokens=False,
    )
    return SentenceTransformer(modules=[word_embedding, pooling])


def criar_avaliador_sts(
    validacao: Dataset,
    name: str = 'sts_val',
    batch_size: int = 32,
) -> EmbeddingSimilarityEvaluator:
    """Cria avaliador de similaridade (Spearman cosseno) na validação combinada STS."""
    return EmbeddingSimilarityEvaluator(
        sentences1=list(validacao['sentence1']),
        sentences2=list(validacao['sentence2']),
        scores=list(validacao['score']),
        main_similarity=SimilarityFunction.COSINE,
        name=name,
        batch_size=batch_size,
        show_progress_bar=False,
    )


def avaliar_em_testes(model: SentenceTransformer, testes: dict[str, Dataset]) -> dict[str, dict[str, Any]]:
    """Avalia o modelo nas 5 bases de teste STS e retorna o dicionário de resultados."""
    resultados: dict[str, dict[str, Any]] = {}
    print('\n=== Avaliação Final nos Conjuntos de Teste STS (Spearman) ===')
    print(f"{'Base':<20} | {'Nosso Modelo':>12} | {'Serafim 100M':>12} | {'Diferença':>10}")
    print('-' * 64)

    spearmans = []
    refs = []
    for nome, ds_test in testes.items():
        cfg = EXPERIMENTS[nome]
        emb1 = model.encode(
            list(ds_test['sentence1']),
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb2 = model.encode(
            list(ds_test['sentence2']),
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sims = (emb1 * emb2).sum(axis=1)
        rho = float(spearmanr(ds_test['score'], sims).statistic)
        ref = float(cfg['paper_spearman'])
        base_ref = float(BERTIMBAU_BASE_SPEARMAN[nome])
        diff = rho - ref
        spearmans.append(rho)
        refs.append(ref)
        resultados[nome] = {
            'label': cfg['label'],
            'variante': STS_VARIANTES[nome],
            'n_pairs': len(ds_test),
            'bertimbau_100m_base': base_ref,
            'spearman': rho,
            'serafim_100m_paper': ref,
            'ganho_sobre_base': rho - base_ref,
            'diff_vs_paper': diff,
        }
        print(f"{cfg['label']:<20} | {rho:12.4f} | {ref:12.4f} | {diff:+10.4f}")

    media_nosso = sum(spearmans) / len(spearmans)
    media_ref = sum(refs) / len(refs)
    print('-' * 64)
    print(f"{'Média simples (5)':<20} | {media_nosso:12.4f} | {media_ref:12.4f} | {media_nosso - media_ref:+10.4f}")
    return resultados


def exportar_artefatos_treino(
    run_tag: str,
    out_dir: Path,
    trainer: Any,
    resumo: dict[str, Any],
    resultados_teste: dict[str, dict[str, Any]],
) -> None:
    """Exporta JSON de resumo e CSVs padronizados em resultados/."""
    resumo_path = out_dir / 'resumo_avaliacao.json'
    resumo_path.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Saída] Resumo JSON salvo em: {resumo_path}')

    resultados_dir = ROOT / 'resultados'
    resultados_dir.mkdir(parents=True, exist_ok=True)

    # 1. CSV de resumo nas 5 bases STS
    resumo_csv = resultados_dir / f'treino_{run_tag}_resumo.csv'
    col_modelo = f'nosso_{run_tag}'
    with resumo_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'base_id', 'base_label', 'variante', 'n_pares_teste',
            'bertimbau_100m_base', col_modelo, 'serafim_100m_artigo',
            'ganho_sobre_base', 'diff_vs_serafim_100m',
        ])
        for base_id in STS_BASES:
            r = resultados_teste[base_id]
            writer.writerow([
                base_id, r['label'], r['variante'], r['n_pairs'],
                f"{r['bertimbau_100m_base']:.4f}",
                f"{r['spearman']:.6f}",
                f"{r['serafim_100m_paper']:.4f}",
                f"{r['ganho_sobre_base']:.6f}",
                f"{r['diff_vs_paper']:.6f}",
            ])
    print(f'[Saída] Resumo CSV salvo em: {resumo_csv}')

    # 2. CSV de histórico de avaliações (por época ou passo)
    eval_logs = [
        entry for entry in getattr(trainer.state, 'log_history', [])
        if 'eval_sts_val_spearman_cosine' in entry
    ]
    if eval_logs:
        melhor_val = max(entry['eval_sts_val_spearman_cosine'] for entry in eval_logs)
        epocas_csv = resultados_dir / f'treino_{run_tag}_epocas.csv'
        with epocas_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'step', 'epoca', 'eval_loss',
                'eval_spearman_cosine', 'eval_pearson_cosine', 'melhor_checkpoint',
            ])
            for entry in eval_logs:
                sp = float(entry['eval_sts_val_spearman_cosine'])
                pr = float(entry.get('eval_sts_val_pearson_cosine', float('nan')))
                el = entry.get('eval_loss', '')
                el_str = f'{float(el):.4f}' if el != '' else ''
                is_best = 'true' if abs(sp - melhor_val) < 1e-12 else 'false'
                writer.writerow([
                    entry.get('step', ''),
                    f"{float(entry.get('epoch', 0.0)):.4f}",
                    el_str,
                    f'{sp:.6f}',
                    f'{pr:.6f}',
                    is_best,
                ])
        print(f'[Saída] Histórico de avaliação CSV salvo em: {epocas_csv}')


def limpar_memoria() -> None:
    """Libera memória RAM e cache CUDA ao final de um treino."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
