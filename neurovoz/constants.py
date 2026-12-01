"""Shared constants, paths, seeds, and task taxonomy for the NeuroVoz study."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "datsets" / "NeuroVoz"
ITALIAN_DIR = ROOT / "datsets" / "italian" / "Italian Parkinson's Voice and Speech"
HOTDESK_DIR = ROOT / "datsets" / "ah-phonation-classification" / "hotdesk-vowels"
WAVLM_CHECKPOINT = Path.home() / ".local/share/neurovox/short-voice/checkpoint"

CACHE_DIR = ROOT / "data" / "neurovoz_cache"
DOCS_DIR = ROOT / "docs" / "neurovoz"
RESULTS_DIR = ROOT / "results" / "neurovoz"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
LATEX_DIR = RESULTS_DIR / "latex"
MODELS_DIR = ROOT / "models" / "neurovoz"

SEED = 42
TEST_FRACTION = 0.20
OUTER_SPLITS = 5
OUTER_REPEATS = 3
INNER_SPLITS = 5
BOOTSTRAP_DRAWS = 2000
PERMUTATION_DRAWS = 500
FDR_ALPHA = 0.05

VOWEL_TASKS = {
    "A": ("A1", "A2", "A3"),
    "E": ("E1", "E2", "E3"),
    "I": ("I1", "I2", "I3"),
    "O": ("O1", "O2", "O3"),
    "U": ("U1", "U2", "U3"),
}

LISTEN_REPEAT_TASKS = (
    "ABLANDADA",
    "ACAMPADA",
    "BARBAS",
    "BURRO",
    "CALLE",
    "CARMEN",
    "DIABLO",
    "GANGA",
    "MANGA",
    "PAN_VINO",
    "PATATA_BLANDA",
    "PERRO",
    "PETACA_BLANCA",
    "PIDIO",
    "SOMBRA",
    "TOMAS",
)

TASK_FAMILY_MAP = {
    **{t: "vowel_a" for t in VOWEL_TASKS["A"]},
    **{t: "vowel_e" for t in VOWEL_TASKS["E"]},
    **{t: "vowel_i" for t in VOWEL_TASKS["I"]},
    **{t: "vowel_o" for t in VOWEL_TASKS["O"]},
    **{t: "vowel_u" for t in VOWEL_TASKS["U"]},
    "PATAKA": "ddk",
    **{t: "listen_repeat" for t in LISTEN_REPEAT_TASKS},
    "FREE": "monologue",
}

GRBAS_FILE_FOR_TASK = {
    "A1": "A1.csv",
    "A2": "A2.csv",
    "A3": "A3.csv",
    "E1": "E1.csv",
    "E2": "E2.csv",
    "E3": "E3.csv",
    "I1": "I1.csv",
    "I2": "I2.csv",
    "I3": "I3.csv",
    "O1": "O1.csv",
    "O2": "O2.csv",
    "O3": "O3.csv",
    "U1": "U1.csv",
    "U2": "U2.csv",
    "U3": "U3.csv",
    "PATAKA": "PATAKA.csv",
    "ABLANDADA": "Ablandada.csv",
    "ACAMPADA": "Acampada.csv",
    "BARBAS": "Barbas.csv",
    "BURRO": "Burro.csv",
    "CALLE": "Calle.csv",
    "CARMEN": "Carmen.csv",
    "DIABLO": "Diablo.csv",
    "GANGA": "Ganga.csv",
    "MANGA": "Manga.csv",
    "PAN_VINO": "Pan_Vino.csv",
    "PATATA_BLANDA": "PatataBlanda.csv",
    "PERRO": "Perro.csv",
    "PETACA_BLANCA": "PetacaBlanca.csv",
    "PIDIO": "Pidio.csv",
    "SOMBRA": "Sombra.csv",
    "TOMAS": "Tomas.csv",
    "FREE": "Free.csv",
}

MODEL_NAME = "MaxAccuVocal"
MODEL_VERSION = "neurovoz-screening-v1.0.0"
DISCLAIMER = "Research screening prototype, not a medical device."
