"""Caminhos estáveis, independentes da pasta de onde o comando é chamado."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.cache'
REVISOES = ROOT / 'config' / 'revisoes'
RESULTADOS = ROOT / 'resultados'
NOTEBOOK = ROOT / 'projeto.ipynb'
