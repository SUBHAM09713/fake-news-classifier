"""Text cleaning, including removal of 'shortcut' clues.

Most real articles in this dataset come from Reuters and start with a dateline
like "WASHINGTON (Reuters) - ...". Many fake ones end with "Featured image via
..." or contain pic.twitter.com links. A model can get very high accuracy just
by spotting these, without reading the actual news. That's data leakage:
it would fail on articles from any other source.

remove_shortcuts() strips these clues so the model has to learn from the
writing itself.
"""

import re

_PATTERNS = [
    r"^.{0,80}?\(reuters\)\s*-\s*",      # "WASHINGTON (Reuters) - " dateline
    r"\breuters\b",
    r"featured image via.*$",
    r"(photo|image) by .*$",
    r"pic\.twitter\.com/\S+",
    r"https?://\S+|www\.\S+",
    r"@\w+",                             # twitter handles
    r"\[via[^\]]*\]",
]
_SHORTCUTS = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in _PATTERNS]


def remove_shortcuts(text: str) -> str:
    for pattern in _SHORTCUTS:
        text = pattern.sub(" ", text)
    return text


def basic_clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)   # keep letters only
    return re.sub(r"\s+", " ", text).strip()


def clean(text: str, strip_shortcuts: bool = True) -> str:
    if strip_shortcuts:
        text = remove_shortcuts(text)
    return basic_clean(text)
