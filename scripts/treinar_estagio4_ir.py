"""Estágio 4 do pipeline Serafim: especialização em Recuperação de Informação (mMARCO PT).

Segue a receita oficial de `PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir`:
- Modelo base e modelo guia congelado: checkpoint do Estágio 3 (`1 -> 2 -> 3`).
- Loss: CachedGISTEmbedLoss (equivalente à GISTEmbedLoss com Gradient Cache para permitir
  batch_size=128 em 6 GB de VRAM) com BatchSamplers.NO_DUPLICATES, lr=1e-5, weight_decay=0.01.
- Dados: pares (anchor=query, positive=passage) do `unicamp-dl/mmarco` em português
  (ou triplas com `--use-triples`), carregados em duas passadas em streaming para respeitar
  o limite de 8 GB de RAM.
- Validação IR: InformationRetrievalEvaluator em `portuguese_queries.dev.small.tsv` +
  `qrels.dev.small.tsv` com corpus de 50.000 passagens (`MRR@10`, `NDCG@10`, `Recall@10`).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from serafim.treino_utils import (
    CACHE_DIR,
    avaliar_em_testes,
    carregar_bases_sts,
    configurar_ambiente,
    construir_ou_carregar_encoder,
    exportar_artefatos_treino,
    limpar_memoria,
    log_hardware,
)

configurar_ambiente()

import torch
from datasets import Dataset
from huggingface_hub import hf_hub_download
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.base.sampler import BatchSamplers
from sentence_transformers.sentence_transformer.evaluation import (
    InformationRetrievalEvaluator,
    SimilarityFunction,
)
from sentence_transformers.sentence_transformer.losses import CachedGISTEmbedLoss

DEFAULT_STAGE3_MODEL = str(ROOT / 'modelos' / 'estagio123_sts_cosent' / 'melhor_modelo')
MMARCO_REPO = 'unicamp-dl/mmarco'
MMARCO_CACHE_DIR = CACHE_DIR / 'mmarco_pt_cache'


def _baixar_arquivos_mmarco() -> dict[str, str]:
    arquivos = {
        'collection': 'data/google/collections/portuguese_collection.tsv',
        'train_queries': 'data/google/queries/train/portuguese_queries.train.tsv',
        'dev_queries': 'data/google/queries/dev/portuguese_queries.dev.small.tsv',
        'dev_qrels': 'data/qrels.dev.small.tsv',
        'train_triples': 'data/triples.train.ids.small.tsv',
    }
    locais: dict[str, str] = {}
    for chave, filename in arquivos.items():
        print(f'[mMARCO] Garantindo arquivo local: {filename}')
        locais[chave] = hf_hub_download(
            repo_id=MMARCO_REPO,
            filename=filename,
            repo_type='dataset',
        )
    return locais


def preparar_dados_mmarco(
    max_pairs: int,
    dev_corpus_size: int = 50000,
    use_triples: bool = False,
    seed: int = 42,
) -> tuple[Dataset, dict[str, str], dict[str, str], dict[str, set[str]]]:
    """Prepara treino e benchmark dev IR em 2 passadas em streaming (< 300 MB RAM) com cache local."""
    MMARCO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dev_cache_path = MMARCO_CACHE_DIR / f'dev_ir_{dev_corpus_size}.json'
    modo = 'triples' if use_triples else 'pairs'
    train_cache_path = MMARCO_CACHE_DIR / f'train_{modo}_{max_pairs}.jsonl'

    if dev_cache_path.exists() and train_cache_path.exists():
        print(f'[mMARCO] Carregando recorte em cache local: {train_cache_path.name} e {dev_cache_path.name}')
        dev_data = json.loads(dev_cache_path.read_text(encoding='utf-8'))
        dev_queries: dict[str, str] = dev_data['queries']
        dev_corpus: dict[str, str] = dev_data['corpus']
        dev_relevant: dict[str, set[str]] = {k: set(v) for k, v in dev_data['relevant_docs'].items()}

        anchors, positives, negatives = [], [], []
        with train_cache_path.open('r', encoding='utf-8') as f:
            for line in f:
                obj = json.loads(line)
                anchors.append(obj['anchor'])
                positives.append(obj['positive'])
                if use_triples:
                    negatives.append(obj['negative'])
        data_dict = {'anchor': anchors, 'positive': positives}
        if use_triples:
            data_dict['negative'] = negatives
        ds_train = Dataset.from_dict(data_dict).shuffle(seed=seed)
        print(
            f'[mMARCO] Cache carregado: train={len(ds_train)} ({modo}) | '
            f'dev_queries={len(dev_queries)} | dev_corpus={len(dev_corpus)}'
        )
        return ds_train, dev_queries, dev_corpus, dev_relevant

    locais = _baixar_arquivos_mmarco()

    # Passada 1a: dev queries + qrels
    dev_queries = {}
    with open(locais['dev_queries'], 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            partes = line.rstrip('\r\n').split('\t', 1)
            if len(partes) == 2:
                dev_queries[partes[0]] = partes[1].strip()

    dev_relevant = defaultdict(set)
    dev_rel_pids: set[str] = set()
    with open(locais['dev_qrels'], 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            partes = line.strip().split('\t')
            if len(partes) < 3:
                partes = line.strip().split()
            if len(partes) >= 4:
                qid, pid, rel = partes[0], partes[2], partes[3]
                if rel != '0' and qid in dev_queries:
                    dev_relevant[qid].add(pid)
                    dev_rel_pids.add(pid)
    dev_queries = {qid: txt for qid, txt in dev_queries.items() if qid in dev_relevant}
    print(f'[mMARCO] Dev small: {len(dev_queries)} queries com {len(dev_rel_pids)} passagens relevantes.')

    # Passada 1b: selecionar pares/triplas únicos de treino a partir de triples.train.ids.small.tsv
    raw_ids: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    needed_qids: set[str] = set()
    needed_pids: set[str] = set(dev_rel_pids)

    print(f'[mMARCO] Lendo IDs de treino ({modo}, limite={max_pairs})...')
    with open(locais['train_triples'], 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            partes = line.rstrip('\r\n').split('\t')
            if len(partes) < 3:
                continue
            qid, pos_pid, neg_pid = partes[0], partes[1], partes[2]
            chave = (qid, pos_pid)
            if not use_triples and chave in seen_pairs:
                continue
            seen_pairs.add(chave)
            raw_ids.append((qid, pos_pid, neg_pid))
            needed_qids.add(qid)
            needed_pids.add(pos_pid)
            if use_triples:
                needed_pids.add(neg_pid)
            if len(raw_ids) >= max_pairs:
                break
    del seen_pairs
    print(f'[mMARCO] Selecionados {len(raw_ids)} exemplos ({len(needed_qids)} queries únicas).')

    # Passada 2a: ler apenas as queries de treino necessárias
    train_q_map: dict[str, str] = {}
    with open(locais['train_queries'], 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            partes = line.rstrip('\r\n').split('\t', 1)
            if len(partes) == 2 and partes[0] in needed_qids:
                train_q_map[partes[0]] = partes[1].strip()
    print(f'[mMARCO] Queries de treino carregadas: {len(train_q_map)}')

    # Passada 2b: streaming único sobre portuguese_collection.tsv (3,27 GB)
    print(
        f'[mMARCO] Varrendo portuguese_collection.tsv em streaming '
        f'(train_pids + {dev_corpus_size} passagens do dev)...'
    )
    passage_map: dict[str, str] = {}
    dev_corpus = {}
    distractors_needed = max(0, dev_corpus_size - len(dev_rel_pids))
    distractors_collected = 0
    total_lidas = 0

    with open(locais['collection'], 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            total_lidas += 1
            partes = line.rstrip('\r\n').split('\t', 1)
            if len(partes) != 2:
                continue
            pid, texto = partes[0], partes[1].strip()
            if not texto:
                continue

            if pid in needed_pids:
                passage_map[pid] = texto
                if pid in dev_rel_pids:
                    dev_corpus[pid] = texto
            elif distractors_collected < distractors_needed:
                dev_corpus[pid] = texto
                distractors_collected += 1

            if total_lidas % 2_000_000 == 0:
                print(
                    f'[mMARCO]   {total_lidas:,} passagens varridas | '
                    f'train_hits={len(passage_map):,} | dev_corpus={len(dev_corpus):,}'
                )
            if len(passage_map) == len(needed_pids) and distractors_collected >= distractors_needed:
                break

    print(
        f'[mMARCO] Varredura concluída ({total_lidas:,} linhas): '
        f'passagens treino={len(passage_map):,} | dev_corpus={len(dev_corpus):,}'
    )

    # Salvar cache dev compacto
    dev_payload = {
        'corpus_size': len(dev_corpus),
        'n_queries': len(dev_queries),
        'queries': dev_queries,
        'corpus': dev_corpus,
        'relevant_docs': {k: sorted(v) for k, v in dev_relevant.items()},
    }
    dev_cache_path.write_text(json.dumps(dev_payload, ensure_ascii=False), encoding='utf-8')
    print(f'[mMARCO] Cache dev salvo em: {dev_cache_path}')

    # Montar e salvar cache de treino compacto
    anchors, positives, negatives = [], [], []
    with train_cache_path.open('w', encoding='utf-8') as f_out:
        for qid, pos_pid, neg_pid in raw_ids:
            q_txt = train_q_map.get(qid)
            p_txt = passage_map.get(pos_pid)
            if not q_txt or not p_txt:
                continue
            if use_triples:
                n_txt = passage_map.get(neg_pid)
                if not n_txt:
                    continue
                anchors.append(q_txt)
                positives.append(p_txt)
                negatives.append(n_txt)
                f_out.write(json.dumps({'anchor': q_txt, 'positive': p_txt, 'negative': n_txt}, ensure_ascii=False) + '\n')
            else:
                anchors.append(q_txt)
                positives.append(p_txt)
                f_out.write(json.dumps({'anchor': q_txt, 'positive': p_txt}, ensure_ascii=False) + '\n')

    del passage_map, train_q_map, raw_ids
    data_dict = {'anchor': anchors, 'positive': positives}
    if use_triples:
        data_dict['negative'] = negatives
    ds_train = Dataset.from_dict(data_dict).shuffle(seed=seed)
    print(f'[mMARCO] Cache treino salvo em: {train_cache_path} ({len(ds_train)} exemplos)')
    return ds_train, dev_queries, dev_corpus, dict(dev_relevant)


def exportar_historico_ir(run_tag: str, trainer) -> None:
    """Exporta histórico de métricas IR (MRR@10, NDCG@10, Recall@10, MAP@100) em CSV."""
    eval_logs = [
        entry for entry in getattr(trainer.state, 'log_history', [])
        if 'eval_mmarco_ir_cosine_mrr@10' in entry
    ]
    if not eval_logs:
        return
    melhor_mrr = max(entry['eval_mmarco_ir_cosine_mrr@10'] for entry in eval_logs)
    out_csv = ROOT / 'resultados' / f'treino_{run_tag}_ir_epocas.csv'
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'step', 'epoca', 'mrr@10', 'ndcg@10', 'recall@10',
            'map@100', 'accuracy@1', 'accuracy@10', 'melhor_checkpoint',
        ])
        for e in eval_logs:
            mrr = float(e['eval_mmarco_ir_cosine_mrr@10'])
            writer.writerow([
                e.get('step', ''),
                f"{float(e.get('epoch', 0.0)):.4f}",
                f"{mrr:.6f}",
                f"{float(e.get('eval_mmarco_ir_cosine_ndcg@10', 0.0)):.6f}",
                f"{float(e.get('eval_mmarco_ir_cosine_recall@10', 0.0)):.6f}",
                f"{float(e.get('eval_mmarco_ir_cosine_map@100', 0.0)):.6f}",
                f"{float(e.get('eval_mmarco_ir_cosine_accuracy@1', 0.0)):.6f}",
                f"{float(e.get('eval_mmarco_ir_cosine_accuracy@10', 0.0)):.6f}",
                'true' if abs(mrr - melhor_mrr) < 1e-12 else 'false',
            ])
    print(f'[Saída] Histórico IR CSV salvo em: {out_csv}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', default=DEFAULT_STAGE3_MODEL)
    parser.add_argument('--guide-model', default=DEFAULT_STAGE3_MODEL)
    parser.add_argument('--max-pairs', type=int, default=120000)
    parser.add_argument('--dev-corpus-size', type=int, default=50000)
    parser.add_argument('--use-triples', action='store_true')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--max-steps', type=int, default=-1)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--mini-batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-seq-length', type=int, default=128)
    parser.add_argument('--eval-steps', type=int, default=250)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run-tag', default='estagio4_ir_mmarco')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--skip-export-csv', action='store_true')
    parser.add_argument('--skip-sts-eval', action='store_true')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA não disponível. Verifique a GPU e o ambiente .venv.')

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / 'modelos' / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    log_hardware('Início Estágio 4')
    print(
        f'[Config] Base={args.base_model} | Guia={args.guide_model} | '
        f'MaxPairs={args.max_pairs} (triples={args.use_triples}) | DevCorpus={args.dev_corpus_size} | '
        f'Epochs={args.epochs} | MaxSteps={args.max_steps} | '
        f'Batch={args.batch_size} (mini={args.mini_batch_size}) | LR={args.lr}'
    )

    inicio = time.perf_counter()
    treino_ir, dev_queries, dev_corpus, dev_relevant = preparar_dados_mmarco(
        max_pairs=args.max_pairs,
        dev_corpus_size=args.dev_corpus_size,
        use_triples=args.use_triples,
        seed=args.seed,
    )

    model = construir_ou_carregar_encoder(args.base_model, max_seq_length=args.max_seq_length)
    print(f'[Guia] Carregando modelo guia congelado de: {args.guide_model}')
    guide = SentenceTransformer(args.guide_model)
    guide.max_seq_length = args.max_seq_length
    guide.eval()
    for p in guide.parameters():
        p.requires_grad = False

    loss_fn = CachedGISTEmbedLoss(
        model=model,
        guide=guide,
        mini_batch_size=args.mini_batch_size,
    )
    print(f'[Guia] must_retokenize={loss_fn.must_retokenize}')

    ir_evaluator = InformationRetrievalEvaluator(
        queries=dev_queries,
        corpus=dev_corpus,
        relevant_docs=dev_relevant,
        name='mmarco_ir',
        corpus_chunk_size=10000,
        batch_size=64,
        main_score_function=SimilarityFunction.COSINE,
        show_progress_bar=False,
        write_csv=True,
    )

    total_steps_est = max(1, (len(treino_ir) // args.batch_size) * args.epochs)
    if args.max_steps > 0:
        total_steps_est = min(total_steps_est, args.max_steps)
    eval_steps = min(args.eval_steps, max(1, total_steps_est))

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / 'checkpoints'),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=0.1,
        fp16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy='steps',
        eval_steps=eval_steps,
        save_strategy='steps',
        save_steps=eval_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model='eval_mmarco_ir_cosine_mrr@10',
        greater_is_better=True,
        logging_steps=max(10, eval_steps // 5),
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        seed=args.seed,
        report_to='none',
    )

    torch.cuda.reset_peak_memory_stats()
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=treino_ir,
        loss=loss_fn,
        evaluator=ir_evaluator,
    )

    print('\n[Treino] Iniciando Estágio 4 (IR / CachedGISTEmbedLoss no mMARCO PT)...')
    train_result = trainer.train()
    duracao_s = time.perf_counter() - inicio
    pico_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    final_model_dir = out_dir / 'melhor_modelo'
    model.save_pretrained(str(final_model_dir))
    print(f'\n[Treino] Estágio 4 concluído em {duracao_s / 60:.2f} min | Pico VRAM: {pico_vram_mb:.1f} MiB')
    print(f'[Treino] Melhor checkpoint salvo em: {final_model_dir}')
    log_hardware('Fim Estágio 4')

    print('\n[Avaliação IR] Avaliando melhor checkpoint no mMARCO-PT dev.small...')
    ir_metrics = ir_evaluator(model, output_path=str(out_dir))
    for k in [
        'mmarco_ir_cosine_mrr@10',
        'mmarco_ir_cosine_ndcg@10',
        'mmarco_ir_cosine_recall@10',
        'mmarco_ir_cosine_map@100',
        'mmarco_ir_cosine_accuracy@1',
        'mmarco_ir_cosine_accuracy@10',
    ]:
        if k in ir_metrics:
            print(f'  {k:<32}: {ir_metrics[k]:.4f}')

    resultados_sts = {}
    media_sts = None
    if not args.skip_sts_eval:
        _, _, testes_sts = carregar_bases_sts(seed=args.seed)
        resultados_sts = avaliar_em_testes(model, testes_sts)
        media_sts = sum(r['spearman'] for r in resultados_sts.values()) / len(resultados_sts)

    resumo = {
        'estagio': 'estagio4_ir_mmarco',
        'run_tag': args.run_tag,
        'base_model': args.base_model,
        'guide_model': args.guide_model,
        'n_train_examples': len(treino_ir),
        'use_triples': args.use_triples,
        'dev_corpus_size': len(dev_corpus),
        'dev_queries': len(dev_queries),
        'epochs': args.epochs,
        'max_steps': args.max_steps,
        'batch_size': args.batch_size,
        'mini_batch_size': args.mini_batch_size,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'max_seq_length': args.max_seq_length,
        'seed': args.seed,
        'duracao_segundos': duracao_s,
        'pico_vram_mib': pico_vram_mb,
        'train_loss': float(train_result.training_loss),
        'ir_metrics': {k: float(v) for k, v in ir_metrics.items()},
        'media_sts_teste': media_sts,
        'gpu': torch.cuda.get_device_name(0),
        'resultados_sts_teste': resultados_sts,
    }

    if not args.skip_export_csv:
        exportar_historico_ir(args.run_tag, trainer)
        if resultados_sts:
            exportar_artefatos_treino(args.run_tag, out_dir, trainer, resumo, resultados_sts)
        else:
            (out_dir / 'resumo_avaliacao.json').write_text(
                json.dumps(resumo, indent=2, ensure_ascii=False),
                encoding='utf-8',
            )

    del trainer, loss_fn, guide, model
    limpar_memoria()


if __name__ == '__main__':
    main()
