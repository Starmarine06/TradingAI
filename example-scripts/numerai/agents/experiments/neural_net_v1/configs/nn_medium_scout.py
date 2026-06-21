CONFIG = {
    'data': {
        'data_version': 'v5.2',
        'embargo_eras': 13,
        'era_col': 'era',
        'feature_set': 'medium',
        'target_col': 'target'
    },
    'model': {
        'type': 'NeuralNetRegressor',
        'params': {
            'hidden_dims': [512, 256, 128],
            'dropout': 0.3,
            'learning_rate': 0.0005,
            'batch_size': 512,
            'epochs': 15,
            'early_stopping_patience': 5,
        }
    },
    'output': {
        'output_dir': 'experiments/neural_net_v1',
        'results_name': 'neural_net_medium_scout'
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
