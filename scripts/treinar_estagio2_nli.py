"""Estágio 2 do pipeline Serafim: NLI supervisionado com CachedGISTEmbedLoss (PLUE).

Constrói triplas (anchor, positive, negative) a partir dos splits de treino de MNLI e SNLI
em português (dlb/plue), treina usando CachedGISTEmbedLoss (equivalente à GISTEmbedLoss com
Gradient Cache para permitir batch_size=64 em 6 GB de VRAM) guiado pelo nosso checkpoint
intermediário do Exp. 1, e seleciona o melhor checkpoint pela validação combinada STS.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from serafim.treino_utils import (
    avaliar_em_testes,
    carregar_bases_sts,
    configurar_ambiente,
    construir_ou_carregar_encoder,
    criar_avaliador_sts,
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
from sentence_transformers.sentence_transformer.losses import CachedGISTEmbedLoss

DEFAULT_STAGE1_MODEL = str(ROOT / 'modelos' / 'estagio1_ct' / 'melhor_modelo')
DEFAULT_GUIDE_MODEL = str(ROOT / 'modelos' / 'estagio3_sts_cosent' / 'melhor_modelo')


def _extrair_colunas_nli(cols: list[str]) -> tuple[str, str, str]:
    col_p = next((c for c in ['premise', 'sentence1', 'text1'] if c in cols), None)
    col_h = next((c for c in ['hypothesis', 'sentence2', 'text2'] if c in cols), None)
    col_l = next((c for c in ['gold_label', 'label'] if c in cols), None)
    if not (col_p and col_h and col_l):
        raise ValueError(f'Colunas NLI não reconhecidas: {cols}')
    return col_p, col_h, col_l


def carregar_triplas_plue(
    dataset_id: str,
    subsets: list[str],
    max_triplets: int,
    seed: int = 42,
) -> Dataset:
    """Constrói triplas (anchor, positive, negative) lendo os TSVs de treino do PLUE em streaming."""
    csv.field_size_limit(10_000_000)
    grupos: dict[str, dict[str, list[str]]] = defaultdict(lambda: {'pos': [], 'neg': []})

    for sub in subsets:
        filename = f'datasets/{sub}/train.tsv'
        print(f'[Dados NLI] Baixando/lendo {dataset_id} :: {filename}...')
        local_tsv = hf_hub_download(
            repo_id=dataset_id,
            filename=filename,
            repo_type='dataset',
        )
        n_total, n_pos, n_neg = 0, 0, 0
        with open(local_tsv, 'r', encoding='utf-8', errors='replace', newline='') as f:
            reader = csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
            if not reader.fieldnames:
                raise ValueError(f'Cabeçalho vazio em {local_tsv}')
            col_p, col_h, col_l = _extrair_colunas_nli(list(reader.fieldnames))
            for row in reader:
                n_total += 1
                lbl = str(row.get(col_l, '')).strip().lower()
                prem = str(row.get(col_p, '')).strip()
                hyp = str(row.get(col_h, '')).strip()
                if not prem or not hyp:
                    continue
                if lbl in ('entailment', '0'):
                    grupos[prem]['pos'].append(hyp)
                    n_pos += 1
                elif lbl in ('contradiction', '2'):
                    grupos[prem]['neg'].append(hyp)
                    n_neg += 1

        print(f'[Dados NLI] {sub}: {n_total} pares lidos (entailment={n_pos}, contradiction={n_neg})')

    triplas: list[tuple[str, str, str]] = []
    for anchor, listas in grupos.items():
        if not listas['pos'] or not listas['neg']:
            continue
        for pos in listas['pos']:
            for neg in listas['neg']:
                triplas.append((anchor, pos, neg))

    del grupos
    rng = random.Random(seed)
    rng.shuffle(triplas)

    total_disponivel = len(triplas)
    if max_triplets > 0 and total_disponivel > max_triplets:
        triplas = triplas[:max_triplets]

    ds_triplas = Dataset.from_dict({
        'anchor': [t[0] for t in triplas],
        'positive': [t[1] for t in triplas],
        'negative': [t[2] for t in triplas],
    })
    print(
        f'[Dados NLI] Triplas geradas: {total_disponivel} disponíveis | '
        f'{len(ds_triplas)} selecionadas para treino.'
    )
    return ds_triplas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', default=DEFAULT_STAGE1_MODEL)
    parser.add_argument('--guide-model', default=DEFAULT_GUIDE_MODEL)
    parser.add_argument('--dataset-id', default='dlb/plue')
    parser.add_argument('--subsets', nargs='+', default=['MNLI', 'SNLI'])
    parser.add_argument('--max-triplets', type=int, default=80000)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=-1)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--mini-batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--max-seq-length', type=int, default=128)
    parser.add_argument('--eval-steps', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run-tag', default='estagio2_nli_gist')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--skip-export-csv', action='store_true')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA não disponível. Verifique a GPU e o ambiente .venv.')

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / 'modelos' / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    log_hardware('Início Estágio 2')
    print(
        f'[Config] Base={args.base_model} | Guia={args.guide_model} | '
        f'MaxTriplets={args.max_triplets} | Epochs={args.epochs} | MaxSteps={args.max_steps} | '
        f'Batch={args.batch_size} (mini={args.mini_batch_size}) | LR={args.lr} | MaxLen={args.max_seq_length}'
    )

    inicio = time.perf_counter()
    _, validacao_sts, testes_sts = carregar_bases_sts(seed=args.seed)
    treino_nli = carregar_triplas_plue(
        dataset_id=args.dataset_id,
        subsets=args.subsets,
        max_triplets=args.max_triplets,
        seed=args.seed,
    )

    model = construir_ou_carregar_encoder(args.base_model, max_seq_length=args.max_seq_length)
    print(f'[Guia] Carregando modelo guia congelado de: {args.guide_model}')
    guide = SentenceTransformer(args.guide_model)
    guide.max_seq_length = args.max_seq_length
    guide.eval()
    for param in guide.parameters():
        param.requires_grad = False

    loss_fn = CachedGISTEmbedLoss(
        model=model,
        guide=guide,
        mini_batch_size=args.mini_batch_size,
    )
    print(f'[Guia] must_retokenize={loss_fn.must_retokenize}')

    evaluator = criar_avaliador_sts(validacao_sts, name='sts_val', batch_size=32)

    total_steps_est = max(1, (len(treino_nli) // args.batch_size) * args.epochs)
    if args.max_steps > 0:
        total_steps_est = min(total_steps_est, args.max_steps)
    eval_steps = min(args.eval_steps, max(1, total_steps_est))

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / 'checkpoints'),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy='steps',
        eval_steps=eval_steps,
        save_strategy='steps',
        save_steps=eval_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model='eval_sts_val_spearman_cosine',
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
        train_dataset=treino_nli,
        loss=loss_fn,
        evaluator=evaluator,
    )

    print('\n[Treino] Iniciando Estágio 2 (NLI / CachedGISTEmbedLoss)...')
    train_result = trainer.train()
    duracao_s = time.perf_counter() - inicio
    pico_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    final_model_dir = out_dir / 'melhor_modelo'
    model.save_pretrained(str(final_model_dir))
    print(f'\n[Treino] Estágio 2 concluído em {duracao_s / 60:.2f} min | Pico VRAM: {pico_vram_mb:.1f} MiB')
    print(f'[Treino] Melhor checkpoint salvo em: {final_model_dir}')
    log_hardware('Fim Estágio 2')

    resultados_teste = avaliar_em_testes(model, testes_sts)
    media_sts = sum(r['spearman'] for r in resultados_teste.values()) / len(resultados_teste)

    resumo = {
        'estagio': 'estagio2_nli_gist',
        'run_tag': args.run_tag,
        'base_model': args.base_model,
        'guide_model': args.guide_model,
        'dataset_id': args.dataset_id,
        'subsets': args.subsets,
        'n_triplets': len(treino_nli),
        'epochs': args.epochs,
        'max_steps': args.max_steps,
        'batch_size': args.batch_size,
        'mini_batch_size': args.mini_batch_size,
        'lr': args.lr,
        'max_seq_length': args.max_seq_length,
        'seed': args.seed,
        'duracao_segundos': duracao_s,
        'pico_vram_mib': pico_vram_mb,
        'train_loss': float(train_result.training_loss),
        'media_sts_teste': media_sts,
        'gpu': torch.cuda.get_device_name(0),
        'resultados_teste': resultados_teste,
    }
    if not args.skip_export_csv:
        exportar_artefatos_treino(args.run_tag, out_dir, trainer, resumo, resultados_teste)

    del trainer, loss_fn, guide, model
    limpar_memoria()


if __name__ == '__main__':
    main()
