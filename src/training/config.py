from typing import Dict, Any

def get_default_config() -> Dict[str, Any]:
    return {
        'window_size': 256,
        'batch_size': 222,
        'learning_rate': 0.0027,
        'epochs': 100,
        'gamma': 0.9949,
        'horizon': 1380,
        'hidden_size': 369,
        'patience': 30,
        'beta_warmup_epochs': 20,
        'prior_std': 0.823,
        'beta_schedule': 'linear',
        'min_epochs': 10,
        'likelihood': 'gaussian',
        'volatility_window': 60,
    }

def get_preset_config(preset: str) -> Dict[str, Any]:
    base = get_default_config()
    
    presets = {
        'fast': {
            'epochs': 50,
            'hidden_size': 64,
            'batch_size': 128,
            'window_size': 128,
            'horizon': 500,
            'volatility_window': 30,
        },
        'research': {
            'epochs': 500,
            'hidden_size': 512,
            'batch_size': 128,
            'window_size': 512,
            'horizon': 2000,
            'learning_rate': 0.0005,
            'volatility_window': 120,
        },
        'cma_optimized': {
            'epochs': 50,
            'hidden_size': 350,
            'batch_size': 200,
            'learning_rate': 0.001,
            'gamma': 0.995,
            'horizon': 1000,
            'patience': 15,
            'beta_warmup_epochs': 10,
            'prior_std': 1.0,
            'beta_schedule': 'cosine',
            'likelihood': 'gaussian',
            'volatility_window': 60,
        }
    }
    
    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(presets.keys())}")
    
    config = base.copy()
    config.update(presets[preset])
    return config

def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    required_keys = [
        'window_size', 'batch_size', 'learning_rate', 'epochs', 
        'gamma', 'horizon', 'hidden_size', 'likelihood', 'volatility_window'
    ]
    
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")
    
    config = config.copy()
    config['window_size'] = int(config['window_size'])
    config['batch_size'] = int(config['batch_size']) 
    config['epochs'] = int(config['epochs'])
    config['hidden_size'] = int(config['hidden_size'])
    config['volatility_window'] = int(config['volatility_window'])
    
    if config['epochs'] <= 0:
        raise ValueError("epochs must be positive")
    if config['batch_size'] <= 0:
        raise ValueError("batch_size must be positive")
    if not 0 < config['gamma'] < 1:
        raise ValueError("gamma must be between 0 and 1")
    if config['likelihood'] not in ['mse', 'gaussian']:
        raise ValueError("likelihood must be 'mse' or 'gaussian'")
    if config['volatility_window'] <= 0:
        raise ValueError("volatility_window must be positive")
        
    return config

def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    result = {}
    for config in configs:
        result.update(config)
    return result