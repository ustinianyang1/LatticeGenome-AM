import logging
import os
import sys

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

class BracketPrefixFormatter(logging.Formatter):
    def format(self, record):
        level_map = {
            'INFO': '[INFO]',
            'WARNING': '[WARNING]',
            'ERROR': '[ERROR]',
            'DEBUG': '[INFO]',
            'CRITICAL': '[ERROR]'
        }
        prefix = level_map.get(record.levelname, '[INFO]')
        msg = super().format(record)
        return f"{prefix} {msg}"

def get_logger(name="LatticeGenome"):
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = BracketPrefixFormatter("%(message)s")
        
        # File handler
        fh = logging.FileHandler("logs/app.log", encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
        # Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
    return logger

logger = get_logger()
