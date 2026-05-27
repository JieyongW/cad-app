"""Configuration loaded from environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Path to cadrille weights (SFT or RL).
# Can be a local directory or a HF repo id like "maksimko123/cadrille-rl".
CKPT = os.environ.get("CADRILLE_CKPT", "maksimko123/cadrille-rl")

# Path to Qwen2-VL processor (tokenizer + image processor).
# The processor files are tiny; just point at the official repo if you didn't pre-download.
PROCESSOR = os.environ.get("CADRILLE_PROCESSOR", "Qwen/Qwen2-VL-2B-Instruct")

# Where to put generated STL/STEP files served by the API.
OUTPUT_DIR = Path(os.environ.get("CADRILLE_OUTPUT_DIR", BASE_DIR / "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Max seconds CadQuery code is allowed to execute in the sandbox subprocess.
CADQUERY_TIMEOUT = float(os.environ.get("CADRILLE_CADQUERY_TIMEOUT", "30"))

# Default generation params
DEFAULT_MAX_NEW_TOKENS = 768
N_POINTS = 256  # cadrille is trained with exactly 256 FPS points
IMG_SIZE = 128  # cadrille uses 128×128 tiles in a 2×2 grid → 256×256 final image
