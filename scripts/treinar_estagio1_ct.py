"""Estágio 1 do pipeline Serafim: Contrastive Tension (não supervisionado em OPUS PT).

Usa ContrastiveTensionLossInBatchNegatives sobre sentenças em português carregadas em
streaming do OPUS (Helsinki-NLP/opus-100, par en-pt), avaliando periodicamente na
validação STS combinada para selecionar o melhor checkpoint.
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
from datasets import Dataset, load_dataset
from sentence_transformers import (
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.losses import (
    ContrastiveTensionLossInBatchNegatives,
)


def carregar_sentencas_opus(
    dataset_id: str,
    dataset_config: str,
    max_sentences: int,
    min_chars: int = 25,
    max_chars: int = 400,
    seed: int = 42,
) -> Dataset:
    """Carrega sentenças únicas em português via streaming para proteger a RAM."""
    print(f'[Dados OPUS] Carregando streaming de {dataset_id} ({dataset_config}) até {max_sentences} sentenças...')
    stream = load_dataset(dataset_id, dataset_config, split='train', streaming=True)

    frases: list[str] = []
    vistas: set[str] = set()
    for item in stream:
        texto = ''
        if 'translation' in item and isinstance(item['translation'], dict):
            texto = str(item['translation'].get('pt', '')).strip()
        elif 'sentence' in item:
            texto = str(item['sentence']).strip()
        elif 'text' in item:
            texto = str(item['text']).strip()

        if len(texto) < min_chars or len(texto) > max_chars:
            continue
        if texto in vistas:
            continue
        vistas.add(texto)
        frases.append(texto)
        if len(frases) >= max_sentences:
            break

    del vistas
    ds = Dataset.from_dict({'sentence': frases}).shuffle(seed=seed)
    print(f'[Dados OPUS] Total coletado: {len(ds)} sentenças únicas.')
    return ds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', default=DEFAULT_BASE_MODEL)
    parser.add_argument('--dataset-id', default='Helsinki-NLP/opus-100')
    parser.add_argument('--dataset-config', default='en-pt')
    parser.add_argument('--max-sentences', type=int, default=80000)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--max-steps', type=int, default=-1)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--grad-accum', type=int, default=1)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--max-seq-length', type=int, default=128)
    parser.add_argument('--eval-steps', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run-tag', default='estagio1_ct')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--skip-export-csv', action='store_true')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA não disponível. Verifique a GPU e o ambiente .venv.')

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / 'modelos' / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    log_hardware('Início Estágio 1')
    print(
        f'[Config] Base={args.base_model} | MaxSent={args.max_sentences} | '
        f'Epochs={args.epochs} | MaxSteps={args.max_steps} | '
        f'Batch={args.batch_size}x{args.grad_accum} | LR={args.lr} | MaxLen={args.max_seq_length}'
    )

    inicio = time.perf_counter()
    _, validacao_sts, testes_sts = carregar_bases_sts(seed=args.seed)
    treino_ct = carregar_sentencas_opus(
        dataset_id=args.dataset_id,
        dataset_config=args.dataset_config,
        max_sentences=args.max_sentences,
        seed=args.seed,
    )

    model = construir_ou_carregar_encoder(args.base_model, max_seq_length=args.max_seq_length)
    loss_fn = ContrastiveTensionLossInBatchNegatives(model=model)
    evaluator = criar_avaliador_sts(validacao_sts, name='sts_val', batch_size=32)

    total_steps_est = max(1, (len(treino_ct) // (args.batch_size * args.grad_accum)) * args.epochs)
    if args.max_steps > 0:
        total_steps_est = min(total_steps_est, args.max_steps)
    eval_steps = min(args.eval_steps, max(1, total_steps_est))

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / 'checkpoints'),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=True,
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
        train_dataset=treino_ct,
        loss=loss_fn,
        evaluator=evaluator,
    )

    print('\n[Treino] Iniciando Estágio 1 (Contrastive Tension)...')
    train_result = trainer.train()
    duracao_s = time.perf_counter() - inicio
    pico_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    final_model_dir = out_dir / 'melhor_modelo'
    model.save_pretrained(str(final_model_dir))
    print(f'\n[Treino] Estágio 1 concluído em {duracao_s / 60:.2f} min | Pico VRAM: {pico_vram_mb:.1f} MiB')
    print(f'[Treino] Melhor checkpoint salvo em: {final_model_dir}')
    log_hardware('Fim Estágio 1')

    resultados_teste = avaliar_em_testes(model, testes_sts)
    media_sts = sum(r['spearman'] for r in resultados_teste.values()) / len(resultados_teste)

    resumo = {
        'estagio': 'estagio1_ct',
        'run_tag': args.run_tag,
        'base_model': args.base_model,
        'dataset_id': args.dataset_id,
        'dataset_config': args.dataset_config,
        'n_sentences': len(treino_ct),
        'epochs': args.epochs,
        'max_steps': args.max_steps,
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
        exportar_artefatos_treino(args.run_tag, out_dir, trainer, resumo, resultados_teste)

    del trainer, loss_fn, model
    limpar_memoria()


if __name__ == '__main__':
    main()
