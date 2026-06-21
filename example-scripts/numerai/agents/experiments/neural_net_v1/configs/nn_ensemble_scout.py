CONFIG = {
    'data': {
        'data_version': 'v5.2',
        'embargo_eras': 13,
        'era_col': 'era',
        'feature_set': 'small',
        'target_col': 'target'
    },
    'model': {
        'type': 'NeuralNetRegressor',
        'params': {
            'hidden_dims': [256, 256, 128],
            'dropout': 0.3,
            'learning_rate': 0.0012,
            'batch_size': 192,
            'epochs': 15,
            'early_stopping_patience': 3,
        }
    },
    'output': {
        'output_dir': 'experiments/neural_net_v1',
        'results_name': 'nn_ensemble_scout'
    },
    'preprocessing': {
        'missing_value': 2.0,
        'nan_missing_all_twos': False
    },
    'training': {
        'cv': {
            'embargo': 13,
            'enabled': True,
            'min_train_size': 0,
            'mode': 'expanding',
            'n_splits': 5
        }
    }
}
