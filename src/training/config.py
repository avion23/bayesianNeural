from typing import Dict, Any

def get_default_config() -> Dict[str, Any]:
    """Returns default training configuration"""
    return {
        'window_size': 256,
        'batch_size': 256, 
        'learning_rate': 0.001,
        'epochs': 100,
        'gamma': 0.99,
        'horizon': 1000,
        'hidden_size': 128,
        'grokking_patience': 50,
        'grokking_threshold': 0.08,
        'beta_warmup_epochs': 20,
        'vol_weight': 0.1,
        'prior_std': 1.0,
        'beta_schedule': 'linear',
        'grokking': False,
        'patience_limit': 30,
        'min_epochs': 10
    }

def get_preset_config(preset: str) -> Dict[str, Any]:
    """Returns preset configurations"""
    base = get_default_config()
    
    presets = {
        'fast': {
            'epochs': 50,
            'hidden_size': 64,
            'batch_size': 128,
            'window_size': 128,
            'horizon': 500
        },
        'research': {
            'epochs': 500,
            'hidden_size': 512,
            'batch_size': 128,
            'window_size': 512,
            'horizon': 2000,
            'learning_rate': 0.0005
        },
        'grokking': {
            'epochs': 250,
            'hidden_size': 344,
            'batch_size': 152,
            'learning_rate': 0.0008654675407006002,
            'gamma': 0.9982562772725936,
            'horizon': 1952,
            'grokking': True,
            'patience_limit': 35,
            'min_epochs': 50,
            'beta_schedule': 'sigmoid',
            'vol_weight': 0.3,
            'prior_std': 0.5
        },
        'cma_optimized': {
            'epochs': 500,
            'hidden_size': 176,
            'batch_size': 256,
            'learning_rate': 0.0006903557223267853,
            'gamma': 0.995710015296936,
            'horizon': 992,
            'grokking_patience': 75,
            'beta_warmup_epochs': 100,
            'vol_weight': 0.15275435149669647,
            'prior_std': 0.9929341673851013,
            'beta_schedule': 'cosine'
        }
    }
    
    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(presets.keys())}")
    
    config = base.copy()
    config.update(presets[preset])
    return config

def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validates and normalizes configuration"""
    required_keys = [
        'window_size', 'batch_size', 'learning_rate', 'epochs', 
        'gamma', 'horizon', 'hidden_size', 'vol_weight'
    ]
    
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")
    
    # Normalize values
    config = config.copy()
    config['window_size'] = int(config['window_size'])
    config['batch_size'] = int(config['batch_size']) 
    config['epochs'] = int(config['epochs'])
    config['hidden_size'] = int(config['hidden_size'])
    config['grokking'] = bool(config.get('grokking', False))
    
    # Validation
    if config['epochs'] <= 0:
        raise ValueError("epochs must be positive")
    if config['batch_size'] <= 0:
        raise ValueError("batch_size must be positive")
    if not 0 < config['gamma'] < 1:
        raise ValueError("gamma must be between 0 and 1")
    if config['vol_weight'] < 0:
        raise ValueError("vol_weight must be non-negative")
        
    return config

def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """Merges multiple configurations, later ones override earlier ones"""
    result = {}
    for config in configs:
        result.update(config)
    return result