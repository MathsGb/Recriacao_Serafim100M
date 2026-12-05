"""Benchmark comparativo de Recuperação de Informação (IR) no mMARCO-PT dev.small (50k passagens).

Avalia sequencialmente no exato mesmo corpus e conjunto de queries:
1. BERTimbau 100M Cru (baseline)
2. Nosso Estágio 1->2->3 (STS, antes do Estágio 4)
3. Nosso Estágio 1->2->3->4 (IR, após o Estágio 4)
4. PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir (Serafim 100M IR oficial)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from serafim.treino_utils import (
    CACHE_DIR,
    DEFAULT_BASE_MODEL,
    configurar_ambiente,
    construir_ou_carregar_encoder,
    limpar_memoria,
    log_hardware,
)

configurar_ambiente()

import torch
from sentence_transformers.sentence_transformer.evaluation import (
    InformationRetrievalEvaluator,
    SimilarityFunction,
)

MMARCO_CACHE_DIR = CACHE_DIR / 'mmarco_pt_cache'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev-corpus-size', type=int, default=50000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-seq-length', type=int, default=128)
    args = parser.parse_args()

    dev_cache_path = MMARCO_CACHE_DIR / f'dev_ir_{args.dev_corpus_size}.json'
    if not dev_cache_path.exists():
        raise FileNotFoundError(
            f'Cache dev IR não encontrado em {dev_cache_path}. '
            'Execute treinar_estagio4_ir.py primeiro para gerá-lo.'
        )

    dev_data = json.loads(dev_cache_path.read_text(encoding='utf-8'))
    queries = dev_data['queries']
    corpus = dev_data['corpus']
    relevant_docs = {k: set(v) for k, v in dev_data['relevant_docs'].items()}

    print(
        f'[Benchmark IR] Carregado {dev_cache_path.name}: '
        f'{len(queries)} queries | {len(corpus)} passagens'
    )

    modelos = [
        ('bertimbau_cru', 'BERTimbau 100M Cru', DEFAULT_BASE_MODEL),
        (
            'nosso_estagio123_sts',
            'Nosso Estágios 1→2→3 (STS)',
            str(ROOT / 'modelos' / 'estagio123_sts_cosent' / 'melhor_modelo'),
        ),
        (
            'nosso_estagio4_ir',
            'Nosso Estágios 1→2→3→4 (IR)',
            str(ROOT / 'modelos' / 'estagio4_ir_mmarco' / 'melhor_modelo'),
        ),
        (
            'serafim_100m_ir_oficial',
            'Serafim 100M IR Oficial',
            'PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir',
        ),
    ]

    evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name='mmarco_ir',
        corpus_chunk_size=10000,
        batch_size=args.batch_size,
        main_score_function=SimilarityFunction.COSINE,
        show_progress_bar=False,
        write_csv=False,
    )

    linhas = []
    print(f"\n{'Modelo':<30} | {'MRR@10':>8} | {'NDCG@10':>8} | {'Rec@10':>8} | {'Acc@1':>8} | {'Tempo':>7}")
    print('-' * 85)

    for model_key, label, model_ref in modelos:
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # Modelos HF SentenceTransformer oficiais (como Serafim IR) carregam direto via SentenceTransformer
        if model_ref.startswith('PORTULAN/'):
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_ref)
            model.max_seq_length = args.max_seq_length
        else:
            model = construir_ou_carregar_encoder(model_ref, max_seq_length=args.max_seq_length)

        metrics = evaluator(model)
        dt = time.perf_counter() - t0
        pico_vram = (torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0

        row = {
            'modelo_id': model_key,
            'modelo_label': label,
            'origem': model_ref,
            'mrr@10': float(metrics['mmarco_ir_cosine_mrr@10']),
            'ndcg@10': float(metrics['mmarco_ir_cosine_ndcg@10']),
            'recall@10': float(metrics['mmarco_ir_cosine_recall@10']),
            'map@100': float(metrics['mmarco_ir_cosine_map@100']),
            'accuracy@1': float(metrics['mmarco_ir_cosine_accuracy@1']),
            'accuracy@3': float(metrics['mmarco_ir_cosine_accuracy@3']),
            'accuracy@5': float(metrics['mmarco_ir_cosine_accuracy@5']),
            'accuracy@10': float(metrics['mmarco_ir_cosine_accuracy@10']),
            'tempo_s': round(dt, 2),
            'pico_vram_mib': round(pico_vram, 1),
        }
        linhas.append(row)
        print(
            f"{label:<30} | {row['mrr@10']:8.4f} | {row['ndcg@10']:8.4f} | "
            f"{row['recall@10']:8.4f} | {row['accuracy@1']:8.4f} | {dt:6.1f}s"
        )

        del model
        limpar_memoria()

    out_csv = ROOT / 'resultados' / f'comparacao_ir_mmarco_{args.dev_corpus_size // 1000}k.csv'
    out_json = ROOT / 'resultados' / f'comparacao_ir_mmarco_{args.dev_corpus_size // 1000}k.json'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        writer.writeheader()
        writer.writerows(linhas)
    out_json.write_text(
        json.dumps(
            {
                'dev_corpus_size': len(corpus),
                'n_queries': len(queries),
                'resultados': linhas,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding='utf-8',
    )
    print(f'\n[Saída] Comparação IR salva em: {out_csv} e {out_json}')
    log_hardware('Fim Benchmark IR')


if __name__ == '__main__':
    main()
