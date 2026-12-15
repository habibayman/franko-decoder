import re
import unicodedata

# strip invisible bidi and zero-width marks
_CONTROLS = re.compile("[\u200b-\u200f\u202a-\u202e\u2066-\u2069\u061c\ufeff]")
_QUOTES = str.maketrans({
    "’": "'", "‘": "'", "´": "'", "`": "'", "ʼ": "'",
    "“": '"', "”": '"', "«": '"', "»": '"',
    "–": "-", "—": "-",
})
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200a\u3000]+")
# join hyphenated arabic articles/clitics: el-kitab -> elkitab
_CLITIC_HYPHEN = re.compile(
    r"(?<![A-Za-z0-9'])((?:[wWbBfFlLkK]?[eE][lL])|[lLbB])-(?=[A-Za-z0-9'])"
)
_SENT_END = re.compile(r"(?<=[.?!؟])\s+")
_TATWEEL = "\u0640"


def _strip_latin_accents(text: str) -> str:
    # fold accented latin letters (e.g. é -> e) without touching arabic marks
    out = []
    for ch in text:
        if ord(ch) > 127 and "LATIN" in unicodedata.name(ch, ""):
            base = unicodedata.normalize("NFKD", ch)
            ch = "".join(c for c in base if not unicodedata.combining(c)) or ch
        out.append(ch)
    return "".join(out)


def normalize_input(text: str, clitic_hyphen: bool = True) -> str:
    # keep case, digits, and apostrophes since they carry arabizi letters
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROLS.sub("", text).translate(_QUOTES)
    text = _strip_latin_accents(text).replace(_TATWEEL, "")
    if clitic_hyphen:
        text = _CLITIC_HYPHEN.sub(r"\1", text)
    return _SPACES.sub(" ", text).strip()


def normalize_target(text: str) -> str:
    # keep raw arabic letters and diacritics untouched
    text = unicodedata.normalize("NFC", text)
    text = _CONTROLS.sub("", text).replace(_TATWEEL, "")
    return _SPACES.sub(" ", text).strip()


def chunk_line(line: str, max_len: int = 384) -> list[str]:
    # split long lines on sentence boundaries first, then spaces
    if len(line) <= max_len:
        return [line]
    pieces, cur = [], ""
    for sent in _SENT_END.split(line):
        if len(cur) + len(sent) + 1 <= max_len:
            cur = f"{cur} {sent}".strip()
            continue
        if cur:
            pieces.append(cur)
        while len(sent) > max_len:
            cut = sent.rfind(" ", 0, max_len)
            cut = cut if cut > 0 else max_len
            pieces.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        cur = sent
    if cur:
        pieces.append(cur)
    return pieces
