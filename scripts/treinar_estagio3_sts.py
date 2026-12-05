"""Estágio 3 do pipeline Serafim: fine-tuning STS supervisionado (CoSENT / AnglE / Cosine).

Combina os splits de treino das 5 bases STS em português (ASSIN2, ASSIN PT-BR,
ASSIN PT-PT, STSb Multi MT e IRIS-STS), seleciona o melhor checkpoint pela
correlação de Spearman na validação combinada e avalia nas 5 bases de teste.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from serafim.treino_utils import (
    DEFAULT_BASE_MODEL,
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
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.losses import (
    AnglELoss,
    CoSENTLoss,
    CosineSimilarityLoss,
)


def criar_loss(loss_name: str, model: SentenceTransformer):
    if loss_name == 'cosent':
        return CoSENTLoss(model)
    if loss_name == 'angle':
        return AnglELoss(model)
    if loss_name == 'cosine':
        return CosineSimilarityLoss(model)
    raise ValueError(f'Loss não suportada: {loss_name}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', default=DEFAULT_BASE_MODEL)
    parser.add_argument('--loss', choices=['cosent', 'angle', 'cosine'], default='cosent')
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--grad-accum', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--max-seq-length', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run-tag', default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--skip-export-csv', action='store_true')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA não disponível. Verifique a GPU e o ambiente .venv.')

    run_tag = args.run_tag or f'estagio3_{args.loss}'
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / 'modelos' / f'estagio3_sts_{args.loss}'
    out_dir.mkdir(parents=True, exist_ok=True)

    log_hardware('Início Estágio 3')
    print(
        f'[Config] Base={args.base_model} | Loss={args.loss} | Epochs={args.epochs} | '
        f'Batch={args.batch_size}x{args.grad_accum} | LR={args.lr} | '
        f'MaxLen={args.max_seq_length} | Tag={run_tag}'
    )

    inicio = time.perf_counter()
    treino, validacao, testes = carregar_bases_sts(seed=args.seed)

    model = construir_ou_carregar_encoder(args.base_model, max_seq_length=args.max_seq_length)
    loss_fn = criar_loss(args.loss, model)
    evaluator = criar_avaliador_sts(validacao, name='sts_val', batch_size=32)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / 'checkpoints'),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=32,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=True,
        eval_strategy='epoch',
        save_strategy='epoch',
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model='eval_sts_val_spearman_cosine',
        greater_is_better=True,
        logging_steps=100,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        seed=args.seed,
        report_to='none',
    )

    torch.cuda.reset_peak_memory_stats()
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=treino,
        eval_dataset=validacao,
        loss=loss_fn,
        evaluator=evaluator,
    )

    print('\n[Treino] Iniciando Estágio 3 (STS)...')
    train_result = trainer.train()
    duracao_s = time.perf_counter() - inicio
    pico_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    final_model_dir = out_dir / 'melhor_modelo'
    model.save_pretrained(str(final_model_dir))
    print(f'\n[Treino] Concluído em {duracao_s / 60:.2f} min | Pico VRAM: {pico_vram_mb:.1f} MiB')
    print(f'[Treino] Melhor checkpoint salvo em: {final_model_dir}')
    log_hardware('Fim Estágio 3')

    resultados_teste = avaliar_em_testes(model, testes)
    media_sts = sum(r['spearman'] for r in resultados_teste.values()) / len(resultados_teste)

    resumo = {
        'estagio': 'estagio3_sts',
        'run_tag': run_tag,
        'base_model': args.base_model,
        'loss': args.loss,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'grad_accum': args.grad_accum,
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
        exportar_artefatos_treino(run_tag, out_dir, trainer, resumo, resultados_teste)

    del trainer, loss_fn, model
    limpar_memoria()


if __name__ == '__main__':
    main()
