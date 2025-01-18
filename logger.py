import logging
import sys
from pathlib import Path

def setup_logger(name, log_file, level=logging.INFO):
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)8s | %(name)15s | %(message)s'
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(file_handler)
    return logger

def init_logging(log_dir='logs'):
    Path(log_dir).mkdir(exist_ok=True)
    
    # Training metrics logger
    train_logger = setup_logger(
        'train', 
        f'{log_dir}/train.log', 
        level=logging.INFO
    )
    
    # Model architecture and data stats logger
    model_logger = setup_logger(
        'model', 
        f'{log_dir}/model.log',
        level=logging.DEBUG
    )
    
    # Optimization parameters logger
    optim_logger = setup_logger(
        'optim',
        f'{log_dir}/optim.log',
        level=logging.DEBUG
    )
    
    return train_logger, model_logger, optim_logger