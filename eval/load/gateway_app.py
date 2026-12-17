import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gateway.app import create_app
from gateway.config import load_settings


def build_gateway_app():
    """Build gateway FastAPI app from LOAD_TEST_CONFIG and LOAD_TEST_ENV."""
    cfg_raw = os.environ.get("LOAD_TEST_CONFIG")
    env_raw = os.environ.get("LOAD_TEST_ENV")
    cfg_path = Path(cfg_raw) if cfg_raw else None
    env_path = Path(env_raw) if env_raw else None
    settings = load_settings(config_path=cfg_path, env_path=env_path)
    return create_app(settings=settings)


app = build_gateway_app()
