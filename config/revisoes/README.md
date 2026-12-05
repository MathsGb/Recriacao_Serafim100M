# Revisões fixadas

Estes JSONs identificam os commits exatos dos modelos e datasets usados nas avaliações. São necessários mesmo quando pesos e dados ainda não foram baixados nesta máquina.

| Arquivos | Papel |
| --- | --- |
| `revisoes.json` | Encoder 100M e teste ASSIN2, primeira referência do projeto |
| `revisoes_assin_ptbr.json`, `revisoes_assin_ptpt.json`, `revisoes_stsb_pt.json`, `revisoes_iris_sts.json` | Mesmo encoder 100M e revisão/configuração de cada base |
| `revisoes_modelo_335m.json` | Checkpoint do encoder 335M |
| `revisoes_335m_*.json` | Encoder 335M associado às mesmas revisões dos testes do 100M |
| `revisoes_modelo_900m.json` | Checkpoint do encoder 900M |
| `revisoes_900m_assin2.json` | Encoder 900M associado ao mesmo teste ASSIN2 |

Os nomes foram preservados durante a reorganização. Os conteúdos não foram substituídos por revisões novas.

Campos principais: `model_id`, `model_revision`, `dataset_id`, `dataset_revision` e, quando aplicável, `dataset_config`. Nos manifests de modelo, existem apenas ID e revisão do encoder.

Os JSONs guardam **identificadores de commits**, não os pesos nem os dados. Os arquivos baixados ficam na `.cache/`, ignorada pelo Git.

Não troque um commit por `main` ao repetir uma avaliação. Uma atualização deliberada de revisão deve ser registrada como mudança de condição experimental. Os metadados de cada execução em `resultados/` devem corresponder a estes arquivos.
