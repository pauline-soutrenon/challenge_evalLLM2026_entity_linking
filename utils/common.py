
import time
import yaml  # type: ignore
import logging
from pathlib import Path
from typing import Dict, Any
from collections.abc import Callable


def load_configuration_file(configuration_file_path: str) -> Dict:
    """Load configuration file from a defined path

    Args:
        configuration_file_path (str): Path to the YAML configuration file.

    Returns:
        Dict: configuration content
    """
    with open(configuration_file_path, "r") as file:
        config = yaml.safe_load(file)
    return config


def setup_logger(name: str = "common", log_file: str = "", level: int = logging.INFO) -> logging.Logger:
    """
    Create or retrieve a logger usable across the whole project

    Args:
        name (str): logger name
        log_file (str): path to a log file. If empty, logs only to console
        level (int): logging level (default: logging.INFO)

    Returns:
        logging.Logger: Configured logger instance
    """

    logger = logging.getLogger(name)

    # If already set
    if getattr(logger, "_is_configured", False):
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Avoid duplicate handlers
    if logger.handlers:
        logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


logger = setup_logger(
    name="common",
    log_file="logs/pipeline.log",
)


def runtime(func: Callable):
    """
    To be used as a wrapper decorator to calculate runtime of a function 

    Args:
        func (Any): function to be called

    Returns:
        Callable: Wrapped function with runtime logging
    """
    def wrapper(*args: Any, **kwargs: Any):
        start_time = time.time()
        result = func(*args, **kwargs)
        logger.info("Runtime : %.2f seconds" % (time.time() - start_time))
        return result
    return wrapper


def extract_label_version(filename: str) -> str:
    """
    Extract the label version from an input filename (assumING that the label version is the last element
    of the filename before the `.json` extension, separated by underscores).

    Example:
        20260510000207_results_6.json -> 6

    Args:
        filename (str): Input filename.

    Returns:
        str: extracted label version
    """
    return filename.rsplit(".json", 1)[0].split("_")[-1]
