"""Character vocabulary and text <-> index conversion.

index 0      -> <blank>  (CTC blank)
index 1      -> ' '      (space)
index 2      -> '        (apostrophe)
index 3..28  -> A-Z
"""
import re

BLANK_IDX = 0
VOCAB = ["<blank>", " ", "'"] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
NUM_CLASSES = len(VOCAB)  # 29

CHAR2IDX = {c: i for i, c in enumerate(VOCAB)}
IDX2CHAR = {i: c for i, c in enumerate(VOCAB)}
IDX2CHAR[BLANK_IDX] = ""

_INVALID = re.compile(r"[^A-Z' ]")


def normalize_text(text: str) -> str:
    """Upper-case, drop characters outside the vocabulary, collapse spaces."""
    text = _INVALID.sub(" ", text.upper())
    return " ".join(text.split())


def encode(text: str) -> list:
    return [CHAR2IDX[c] for c in normalize_text(text)]


def decode(indices) -> str:
    return "".join(IDX2CHAR[int(i)] for i in indices if int(i) != BLANK_IDX)


_ONES = ["ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
         "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN",
         "SEVENTEEN", "EIGHTEEN", "NINETEEN"]
_TENS = ["", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY"]


def integer_to_words(value: int) -> str:
    value = int(value)
    if 0 <= value < 20:
        return _ONES[value]
    if value < 100:
        tens, remainder = divmod(value, 10)
        return _TENS[tens] if remainder == 0 else f"{_TENS[tens]} {_ONES[remainder]}"
    if value < 1000:
        hundreds, remainder = divmod(value, 100)
        prefix = f"{_ONES[hundreds]} HUNDRED"
        return prefix if remainder == 0 else f"{prefix} {integer_to_words(remainder)}"
    raise ValueError("Only numbers below 1000 are supported")


def number_to_words(value: float | int) -> str:
    """Convert a size in millimeters to normalized spoken words."""
    if float(value).is_integer():
        return integer_to_words(int(value))
    text = f"{float(value):.1f}".rstrip("0").rstrip(".")
    integer, decimal = text.split(".", 1)
    digits = " ".join(_ONES[int(digit)] for digit in decimal)
    return f"{integer_to_words(int(integer))} POINT {digits}"
