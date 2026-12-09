"""WildQuest Streamlit user interface (issue #13)."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_SRC = REPO_ROOT / "Code" / "src"
if str(CODE_SRC) not in sys.path:
    sys.path.insert(0, str(CODE_SRC))
