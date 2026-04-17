from pathlib import Path


class Config:
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data"
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{BASE_DIR / 'squat_annotations.db'}"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    MAX_CONTENT_LENGTH = 512 * 1024 * 1024
    CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "stgcn.pt"
