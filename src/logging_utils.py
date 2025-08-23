import json
import logging
import sys
from types import SimpleNamespace

LOGGER_NAME = "bnn_trader"
LOG_FILE_JSON = "bnn_trader_batch_logs.jsonl"
GROKKING_LEVEL_NUM = 25
GROKKING_LEVEL_NAME = "GROKKING"

class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }
        
        extra_data = {
            key: val for key, val in record.__dict__.items() 
            if key not in logging.LogRecord.__dict__
        }
        if extra_data:
            log_data.update(extra_data)

        return json.dumps(log_data)

def setup_logging():
    logging.addLevelName(GROKKING_LEVEL_NUM, GROKKING_LEVEL_NAME)

    def grokking(self, message, *args, **kws):
        if self.isEnabledFor(GROKKING_LEVEL_NUM):
            self._log(GROKKING_LEVEL_NUM, message, args, **kws)

    logging.Logger.grokking = grokking
    
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        "[%(asctime)s] %(message)s", 
        datefmt="%H:%M:%S"
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOG_FILE_JSON, mode='w')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JsonFormatter())
    logger.addHandler(file_handler)

    return logger