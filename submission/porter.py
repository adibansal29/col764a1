"""
submission/porter.py — the Porter stemmer.

Written from the description in Porter (1980), "An algorithm for suffix
stripping". NLTK has one and the assignment allows it, but the grading
container runs without network access and a missing package there is a zero,
so this has no imports at all. Verified against NLTK during development.

The algorithm strips suffixes in five ordered steps, each gated on the
"measure" of what would be left. Writing a word as [C](VC){m}[V], m is that
repeat count -- roughly how many syllables of stem there are. Requiring m > 0
or m > 1 before stripping is what stops "relate" losing its -ate when "rel"
would be left.

Y is the awkward one: a consonant at the start or after a vowel ("toy"), a
vowel after a consonant ("cry"). _cv_form() settles it once per word.
"""
from typing import List, Tuple

_VOWELS = frozenset("aeiou")

# Applied in order; the first matching suffix in each step wins, so longer
# suffixes have to be listed before the shorter ones they end with
# ("ational" before "tional", "ization" before "ation", "ement" before "ment"
# before "ent").
_STEP2: List[Tuple[str, str]] = [
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
    ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
    ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
    ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
    ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
]

_STEP3: List[Tuple[str, str]] = [
    ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
    ("ical", "ic"), ("ful", ""), ("ness", ""),
]

_STEP4: List[str] = [
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
    "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
]


def _cv_form(word: str) -> str:
    """Consonant/vowel pattern of `word`, resolving y from its left context."""
    form = []
    for i, ch in enumerate(word):
        if ch in _VOWELS:
            form.append("v")
        elif ch == "y":
            # Consonant at the start or straight after a vowel, vowel otherwise.
            form.append("c" if (i == 0 or form[i - 1] == "v") else "v")
        else:
            form.append("c")
    return "".join(form)


def _measure(form: str) -> int:
    """m, the number of VC repeats in a [C](VC){m}[V] reading of the pattern."""
    n = len(form)
    i = 0
    while i < n and form[i] == "c":
        i += 1
    m = 0
    while i < n:
        while i < n and form[i] == "v":
            i += 1
        if i >= n:
            break
        m += 1
        while i < n and form[i] == "c":
            i += 1
    return m


def _has_vowel(form: str) -> bool:
    return "v" in form


def _ends_double_consonant(word: str, form: str) -> bool:
    return len(word) >= 2 and form[-1] == "c" and word[-1] == word[-2]


def _ends_cvc(word: str, form: str) -> bool:
    """Consonant-vowel-consonant where the final consonant is not w, x or y.

    The exclusion is what keeps "-e" off words like "row" and "fix" in step 5a.
    """
    return (
        len(word) >= 3
        and form[-3:] == "cvc"
        and word[-1] not in "wxy"
    )


def _step1a(word: str) -> str:
    """Plurals: sses -> ss, ies -> i, ss stays, trailing s goes."""
    if word.endswith("sses") or word.endswith("ies"):
        return word[:-2]
    if word.endswith("ss"):
        return word
    if word.endswith("s"):
        return word[:-1]
    return word


def _step1b(word: str) -> str:
    """Past tense and gerunds: -eed, -ed, -ing."""
    tidy_up = False
    if word.endswith("eed"):
        if _measure(_cv_form(word[:-3])) > 0:
            word = word[:-1]
    elif word.endswith("ed"):
        if _has_vowel(_cv_form(word[:-2])):
            word = word[:-2]
            tidy_up = True
    elif word.endswith("ing"):
        if _has_vowel(_cv_form(word[:-3])):
            word = word[:-3]
            tidy_up = True

    if not tidy_up:
        return word

    # Stripping -ed/-ing can leave something unpronounceable, so patch it up:
    # "conflat" -> "conflate", "hopp" -> "hop", "fil" -> "file".
    form = _cv_form(word)
    if word.endswith(("at", "bl", "iz")):
        return word + "e"
    if _ends_double_consonant(word, form) and word[-1] not in "lsz":
        return word[:-1]
    if _measure(form) == 1 and _ends_cvc(word, form):
        return word + "e"
    return word


def _step1c(word: str) -> str:
    """Terminal y becomes i, so "happy" and "happier" meet at "happi"."""
    if word.endswith("y") and _has_vowel(_cv_form(word[:-1])):
        return word[:-1] + "i"
    return word


def _replace_suffix(word: str, rules) -> str:
    """First matching rule in `rules` wins, and only if the stem it leaves has
    m > 0.  Used for steps 2 and 3, which differ only in their rule table."""
    for suffix, replacement in rules:
        if word.endswith(suffix):
            stem_part = word[: -len(suffix)]
            if _measure(_cv_form(stem_part)) > 0:
                return stem_part + replacement
            break
    return word


def _step4(word: str) -> str:
    """Strip derivational endings, but only off a stem with m > 1."""
    for suffix in _STEP4:
        if word.endswith(suffix):
            stem_part = word[: -len(suffix)]
            # -ion only comes off something still ending s or t, so "relation"
            # reduces but "lion" does not.
            if suffix == "ion" and not stem_part.endswith(("s", "t")):
                break
            if _measure(_cv_form(stem_part)) > 1:
                return stem_part
            break
    return word


def _step5(word: str) -> str:
    """Drop a trailing e, and collapse a double l, where the measure allows."""
    if word.endswith("e"):
        stem_part = word[:-1]
        form = _cv_form(stem_part)
        m = _measure(form)
        if m > 1 or (m == 1 and not _ends_cvc(stem_part, form)):
            word = stem_part

    form = _cv_form(word)
    if word.endswith("l") and _ends_double_consonant(word, form) and _measure(form) > 1:
        word = word[:-1]
    return word


def stem(word: str) -> str:
    """Return the Porter stem of `word`, which must already be lowercase.

    Words of two letters or fewer come back unchanged — there is nothing to
    strip that would leave a stem behind.  This is the guard in Porter's own C
    implementation, marked there as a departure from the paper.
    """
    if len(word) <= 2:
        return word
    word = _step1a(word)
    word = _step1b(word)
    word = _step1c(word)
    word = _replace_suffix(word, _STEP2)
    word = _replace_suffix(word, _STEP3)
    word = _step4(word)
    return _step5(word)
