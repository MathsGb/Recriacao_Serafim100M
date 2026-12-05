# Próximos passos e critérios de conclusão

Estado de referência: **26/10/2026**. Esta lista separa avaliações pendentes da reconstrução do treinamento. As quatro bases restantes do 900M ainda não foram adicionadas às opções do runner.

## 1. Próxima etapa imediata: 900M no ASSIN PT-BR

Referência da tabela 3: **Spearman = 0,7883**.

Trabalho necessário:

1. Acrescentar a combinação `900m-assin-ptbr` ao registro em `src/serafim/configuracoes.py`, reutilizando a configuração dos dados PT-BR e sua revisão atual.
2. Manter o checkpoint 900M fixado; começar com float32, lote 8 e limite de 128 tokens já utilizados no ASSIN2.
3. Acrescentar sua seção e resumo ao gerador `scripts/gerar_notebook.py`; o runner obtém as opções do registro de configurações.
4. Executar apenas essa combinação na GPU, conferindo a memória.
5. Validar os artefatos, comparar com o CSV dos autores e atualizar notebook, README e este plano.

**Não há comando funcional para essa combinação ainda.** Primeiro é necessário implementar os itens acima. Não basta escrever um nome novo em `--experiment`.

## 2. Completar a linha STS do 900M

Após validar PT-BR, seguir uma base por vez:

| Base | Referência no artigo | Situação |
| --- | ---: | --- |
| ASSIN2 | 0,8267 | Concluída: 0,8266516662 |
| ASSIN PT-BR | 0,7883 | Próxima; não implementada |
| ASSIN PT-PT | 0,8307 | Pendente; não implementada |
| STSb em português | 0,8570 | Pendente; não implementada |
| IRIS-STS | 0,8231 | Pendente; não implementada |

Os modelos 100M e 335M já concluíram suas cinco bases. Não é necessário refazer suas inferências a cada nova etapa; os registros podem ser conferidos e reutilizados.

## 3. Avaliar os encoders de comparação

O artigo compara os Serafim com outros 16 encoders na tabela 3: quatro STJ-IRIS, seis encoders base e seis modelos multilíngues ou de inglês. Isso corresponde a **80 combinações de modelo e base**, ainda não avaliadas neste projeto.

Antes de ampliar:

- obter IDs e revisões dos modelos da tabela 5;
- definir pooling e processamento adequados para cada arquitetura, sem assumir que todos se comportam como Sentence Transformers;
- verificar dependências, memória e versões;
- executar primeiro uma base para conferir o protocolo;
- manter resultados separados dos Serafim e marcar adaptações de protocolo.

## 4. Reproduzir a avaliação de IR

A tabela 4 contém **13 avaliações de recuperação**. Nenhuma foi executada aqui.

Pendências prévias: localizar ou reconstruir de forma documentada a tradução de teste dos autores, confirmar passagens candidatas e julgamentos, definir o avaliador MRR@10 e planejar processamento/armazenamento do mMARCO. A coleção tem milhões de passagens; o custo é diferente do teste STS.

Uma avaliação com subconjunto ou tradução diferente pode ser uma adaptação útil, mas deve ser identificada como tal, sem tratar seus números como reprodução equivalente da tabela original.

## 5. Consolidar análise e relatório

Quando o escopo de avaliação acordado estiver concluído:

- produzir tabelas publicadas × reproduzidas × diferenças;
- explicar contagens, precisão, versões e mudanças de protocolo;
- discutir custo e desempenho entre tamanhos;
- analisar os casos em que o modelo maior não vence, como 100M versus 335M no IRIS-STS;
- registrar limitações e separar evidência observada de explicações ainda não verificadas;
- preparar o texto e as figuras do trabalho do grupo, com citações do artigo, modelos e datasets.

## 6. Treinamento original: escopo adicional

Se o trabalho precisar reproduzir a construção dos modelos, ainda será necessário implementar CT → NLI/GISTEmbed → STS/CoSENT ou AnglE → IR/GISTEmbed, preparar os corpora e reconstruir o modelo guia e a seleção dos checkpoints. Não existe pipeline de treinamento neste repositório.

Essa parte exige esclarecer informações ausentes e planejar tempo, GPU e volume de dados. Uma execução bem-sucedida de inferência na RTX 3050 não comprova viabilidade do treinamento completo nessa placa.

## Como medir a cobertura do artigo

| Escopo | Total de combinações | Concluídas |
| --- | ---: | ---: |
| Serafim STS, três tamanhos × cinco bases | 15 | 11 |
| Outros encoders STS | 80 | 0 |
| IR | 13 | 0 |
| Total das duas tabelas principais | **108** | **11** |

Faltam **97 combinações de avaliação** para cobrir as duas tabelas, incluindo as quatro bases do 900M. Isso não equivale a 97 implementações distintas: o código de avaliação é reutilizável. O treinamento e a análise do relatório são tarefas adicionais e não entram nessa contagem.

## Critério de conclusão de uma nova avaliação

Uma etapa só deve ser marcada como concluída quando houver:

1. checkpoint e dados com revisões fixadas;
2. contagem e configuração do teste verificadas;
3. predições, métricas e metadados exportados;
4. conferência das métricas e hashes;
5. comparação com referência original, inclusive se houver divergência;
6. resumo, notebook e documentação atualizados;
7. revisão por outro integrante do grupo.

Coincidir em quatro casas é um resultado a relatar, não um requisito para esconder ou descartar execuções divergentes. Não ajuste parâmetros usando o teste para aproximar artificialmente o número publicado.
