import sys
from pathlib import Path

# Make tools/ importable in tests (review_core, etc.).
sys.path.insert(0, str(Path(__file__).parent / "tools"))
