# Perfis de dependências

| Perfil | Finalidade |
| --- | --- |
| `consulta.txt` | Notebook em consulta e validação local; sem PyTorch e sem CUDA |
| `lock-cuda.txt` | Lista completa das versões do ambiente CUDA utilizado nas avaliações |
| `lock-cpu.txt` | Lista completa preservada da primeira execução CPU |
| `base.txt` | Dependências principais sem fixação de versões; referência para desenvolvimento |

Instale o perfil adequado com o executável do ambiente virtual, por exemplo:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/consulta.txt
```

O ambiente original foi executado em Windows com Python 3.14.6. O perfil CUDA fixa PyTorch 2.11.0 + CUDA 12.8; o perfil CPU histórico usa PyTorch 2.14.1. Os arquivos completos foram movidos para esta pasta sem alterar suas versões.

O perfil de consulta fixa as bibliotecas necessárias para ler os artefatos e executar o notebook sem inferência. Para carregar encoders, instale o perfil completo apropriado. Instalar o perfil de consulta sobre um ambiente já completo não desinstala os pacotes existentes.

Use ambientes separados se precisar comparar os dois perfis completos. Não substitua o arquivo de versões original por um `pip freeze` de outro computador sem documentar a nova condição experimental.

Instruções de CPU/GPU, kernel e execução estão em [docs/EXECUCAO.md](../docs/EXECUCAO.md).
