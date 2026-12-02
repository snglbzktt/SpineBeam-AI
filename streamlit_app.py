"""Streamlit Community Cloud giriş noktası: v3 web arayüzünü çalıştırır."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "v3"))

from web_app import main  # noqa: E402

main()
