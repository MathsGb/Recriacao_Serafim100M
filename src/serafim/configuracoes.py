"""Encoders, bases, referências e nomes dos artefatos implementados.

Os commits efetivos ficam em config/revisoes/. Não contém treinamento.
"""

MODEL_ID = 'PORTULAN/serafim-100m-portuguese-pt-sentence-encoder'
MODEL_335M_ID = 'PORTULAN/serafim-335m-portuguese-pt-sentence-encoder'
MODEL_900M_ID = 'PORTULAN/serafim-900m-portuguese-pt-sentence-encoder'
MODEL_DIMENSIONS = {MODEL_ID: 768, MODEL_335M_ID: 1024, MODEL_900M_ID: 1536}
EXPERIMENTS = {
    'assin2': {
        'dataset_id': 'nilc-nlp/assin2', 'dataset_config': None,
        'label': 'ASSIN2', 'expected_test_pairs': 2448, 'paper_spearman': 0.8214,
        'original_csv': 'eval/similarity_evaluation_assin2-test_results.csv',
        'lock_file': 'revisoes.json', 'output_name': 'serafim100m_assin2',
    },
    'assin-ptbr': {
        'dataset_id': 'nilc-nlp/assin', 'dataset_config': 'ptbr',
        'label': 'ASSIN PT-BR', 'expected_test_pairs': 2000, 'paper_spearman': 0.7871,
        'original_csv': 'eval/similarity_evaluation_assin-ptbr-test_results.csv',
        'lock_file': 'revisoes_assin_ptbr.json', 'output_name': 'serafim100m_assin_ptbr',
    },
    'assin-ptpt': {
        'dataset_id': 'nilc-nlp/assin', 'dataset_config': 'ptpt',
        'label': 'ASSIN PT-PT', 'expected_test_pairs': 2000, 'paper_spearman': 0.8119,
        'original_csv': 'eval/similarity_evaluation_assin-ptpt-test_results.csv',
        'lock_file': 'revisoes_assin_ptpt.json', 'output_name': 'serafim100m_assin_ptpt',
    },
    'stsb-pt': {
        'dataset_id': 'PhilipMay/stsb_multi_mt', 'dataset_config': 'pt',
        'label': 'STSb em português', 'expected_test_pairs': 1379, 'paper_spearman': 0.8350,
        'original_csv': 'eval/similarity_evaluation_stsb-multi-mt-pt-test_results.csv',
        'lock_file': 'revisoes_stsb_pt.json', 'output_name': 'serafim100m_stsb_pt',
        'rename_columns': {'sentence1': 'premise', 'sentence2': 'hypothesis',
                           'similarity_score': 'relatedness_score'},
        'score_range': [0, 5],
    },
    'iris-sts': {
        'dataset_id': 'stjiris/IRIS_sts', 'dataset_config': None,
        'label': 'IRIS-STS', 'expected_test_pairs': 556, 'paper_spearman': 0.8290,
        'original_csv': 'eval/similarity_evaluation_iris-sts-test_results.csv',
        'lock_file': 'revisoes_iris_sts.json', 'output_name': 'serafim100m_iris_sts',
        'rename_columns': {'sentence1': 'premise', 'sentence2': 'hypothesis'},
        'score_range': [0, 5],
    },
}
# A preparação dos dados é compartilhada; pesos, referências e saídas são próprios.
REFERENCES_335M = {'assin2': 0.8323, 'assin-ptbr': 0.7978, 'assin-ptpt': 0.8210,
                   'stsb-pt': 0.8486, 'iris-sts': 0.8226}
for base, reference in REFERENCES_335M.items():
    cfg_335m = dict(EXPERIMENTS[base])
    cfg_335m.update({
        'model_id': MODEL_335M_ID, 'model_label': 'Serafim 335M',
        'data_experiment': base, 'paper_spearman': reference,
        'lock_file': 'revisoes_335m_' + base.replace('-', '_') + '.json',
        'output_name': cfg_335m['output_name'].replace('serafim100m_', 'serafim335m_'),
    })
    EXPERIMENTS['335m-' + base] = cfg_335m
cfg_900m = dict(EXPERIMENTS['assin2'])
cfg_900m.update({
    'model_id': MODEL_900M_ID, 'model_label': 'Serafim 900M', 'data_experiment': 'assin2',
    'paper_spearman': 0.8267, 'lock_file': 'revisoes_900m_assin2.json',
    'output_name': 'serafim900m_assin2', 'inference_batch_size': 8,
})
EXPERIMENTS['900m-assin2'] = cfg_900m
