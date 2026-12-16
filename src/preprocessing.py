"""Text preprocessing utilities aligned with notebook 03_preprocessing.ipynb."""

import html
import re
from functools import lru_cache
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

NORMALIZATION_DICT = {
    # Negation
    "gk": "tidak", "ga": "tidak", "gak": "tidak",
    "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "tdk": "tidak", "g": "tidak",
    "gada": "tidak ada", "gak ada": "tidak ada",
    # Intensifiers
    "bgt": "banget", "bgtt": "banget", "bget": "banget",
    "bngett": "banget", "bingit": "banget",
    # App-specific
    "apk": "aplikasi", "apl": "aplikasi", "aplikasinya": "aplikasi",
    "eror": "error", "eroor": "error",
    "lemot": "lambat", "lemoot": "lambat", "lmot": "lambat",
    # Common words
    "yg": "yang", "dgn": "dengan", "krn": "karena",
    "udh": "sudah", "udah": "sudah", "blm": "belum",
    "trs": "terus", "tp": "tapi", "dr": "dari",
    "aja": "saja", "aj": "saja",
    "sm": "sama", "jg": "juga", "jga": "juga",
    "emg": "memang", "emng": "memang",
    "knp": "kenapa", "knpa": "kenapa",
    # Pronouns
    "sy": "saya", "gw": "saya", "gua": "saya",
    "aku": "saya", "ak": "saya",
    "lu": "kamu", "lo": "kamu", "km": "kamu",
}

PROTECTED_WORDS = {
    "tidak", "bukan", "belum", "jangan",
    "sangat", "lebih", "paling", "sekali", "banget",
    "tapi", "namun", "tetapi", "meskipun", "padahal",
}


@lru_cache(maxsize=1)
def _get_stopwords() -> set[str]:
    factory = StopWordRemoverFactory()
    return set(factory.get_stop_words()) - PROTECTED_WORDS


@lru_cache(maxsize=1)
def _get_stemmer():
    return StemmerFactory().create_stemmer()


def clean_text(text: str) -> str:
    """Lowercase, unescape HTML, strip URLs, and keep alphanumeric tokens."""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text: str) -> str:
    """Normalize Indonesian slang and abbreviations."""
    return " ".join(NORMALIZATION_DICT.get(w, w) for w in text.split())


def remove_stopwords(text: str) -> str:
    """Remove stopwords while preserving negation and contrast words."""
    stopwords = _get_stopwords()
    return " ".join(w for w in text.split() if w not in stopwords or w in PROTECTED_WORDS)


def light_stemming(text: str) -> str:
    """Apply Sastrawi stemming while skipping protected sentiment words."""
    stemmer = _get_stemmer()
    return " ".join(w if w in PROTECTED_WORDS else stemmer.stem(w) for w in text.split())


def preprocess_for_svm(text: str) -> str:
    """Full preprocessing pipeline matching `text_svm` used during training."""
    cleaned = clean_text(text)
    normalized = normalize_text(cleaned)
    no_stop = remove_stopwords(normalized)
    return light_stemming(no_stop)


def preprocess_for_indobert(text: str) -> str:
    """Light cleaning pipeline matching `text_indobert`."""
    return clean_text(text)
