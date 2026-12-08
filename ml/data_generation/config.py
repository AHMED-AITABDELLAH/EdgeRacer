from pathlib import Path
import yaml

# Project root:
# project/ml/data_generation/config.py -> project/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_FILE = Path(__file__).parent / "config.yaml"


def load_config():
    """Load and validate the YAML configuration."""

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_FILE}"
        )

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("The YAML configuration must contain a mapping.")

    # Validate required sections.
    required_sections = [
        "sensor",
        "window",
        "dataset",
        "actions",
        "simulation",
        "output",
    ]

    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing configuration section: {section}")

    # Validate sensor settings.
    if config["sensor"]["sample_rate"] <= 0:
        raise ValueError("Sensor sample_rate must be greater than zero.")

    if len(config["sensor"]["channels"]) != 6:
        raise ValueError("Expected exactly 6 sensor channels.")

    # Validate window settings.
    if config["window"]["duration"] <= 0:
        raise ValueError("Window duration must be positive.")

    overlap = config["window"]["overlap"]

    if not 0 <= overlap < 1:
        raise ValueError("Window overlap must be between 0 and 1.")

    # Validate dataset settings.
    if config["dataset"]["number_of_recordings"] <= 0:
        raise ValueError("Number of recordings must be positive.")

    if config["dataset"]["recording_duration"] <= 0:
        raise ValueError("Recording duration must be positive.")

    if not config["actions"]:
        raise ValueError("At least one action class is required.")

    # Convert configured output paths into absolute project paths.
    for key in ["raw_directory", "processed_directory"]:
        config["output"][key] = (
            PROJECT_ROOT / config["output"][key]
        ).resolve()

    return config


# Load configuration once when this module is imported.
CONFIG = load_config()

# Expose commonly used settings.
SAMPLE_RATE = CONFIG["sensor"]["sample_rate"]
SENSOR_CHANNELS = CONFIG["sensor"]["channels"]

WINDOW_DURATION = CONFIG["window"]["duration"]
WINDOW_SIZE = int(SAMPLE_RATE * WINDOW_DURATION)

WINDOW_OVERLAP = CONFIG["window"]["overlap"]
WINDOW_STEP = int(WINDOW_SIZE * (1 - WINDOW_OVERLAP))

ACTIONS = CONFIG["actions"]

NUMBER_OF_RECORDINGS = CONFIG["dataset"]["number_of_recordings"]
RECORDING_DURATION = CONFIG["dataset"]["recording_duration"]
RANDOM_SEED = CONFIG["dataset"]["random_seed"]

MIN_SEGMENT_DURATION = CONFIG["simulation"]["min_segment_duration"]
MAX_SEGMENT_DURATION = CONFIG["simulation"]["max_segment_duration"]

RAW_DATA_DIR = CONFIG["output"]["raw_directory"]
PROCESSED_DATA_DIR = CONFIG["output"]["processed_directory"]

SAVE_RAW_CSV = CONFIG["output"]["save_raw_csv"]
SAVE_PROCESSED_CSV = CONFIG["output"]["save_processed_csv"]
SAVE_PROCESSED_NPZ = CONFIG["output"]["save_processed_npz"]
