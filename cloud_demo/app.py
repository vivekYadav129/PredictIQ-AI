"""Streamlit Community Cloud entrypoint. Run from the repository root."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["PREDICTIQ_PUBLIC_DEMO"] = "1"
os.environ["PREDICTIQ_MODELS_DIR"] = str(ROOT / "cloud_demo" / "weights")
runpy.run_path(str(ROOT / "frontend" / "streamlit_app.py"), run_name="__main__")
