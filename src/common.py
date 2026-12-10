import re, hashlib
from functools import lru_cache

# Spelling variants mapped to one form so "same meaning, different spelling" is not counted as different.
VARIANTS = [("sulphate", "sulfate"), ("sulph", "sulf"), ("ischaemi", "ischemi"), ("oedema", "edema"),
            ("haemo", "hemo"), ("haema", "hema"), ("anaemi", "anemi"), ("aemi", "emi"),
            ("oesoph", "esoph"), ("paediatric", "pediatric"), ("oestr", "estr"), ("tumour", "tumor"),
            ("colour", "color"), ("centre", "center"), ("fibre", "fiber"), ("litre", "liter"),
            ("behaviour", "behavior"), ("leukaemia", "leukemia")]

def normalize_surface(s):
    s = s.lower().replace("-", " ").replace("/", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _singular(w):
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and not w.endswith(("ss", "us", "is")) and w.endswith("s"):
        return w[:-1]
    return w

@lru_cache(maxsize=2000000)
def canon_key(s):
    s = normalize_surface(s)
    for a, b in VARIANTS:
        s = s.replace(a, b)
    return " ".join(_singular(w) for w in s.split())

def clean_abbr(tok):
    return tok.strip(".,;:()[]{}\"'")

def norm_text_hash(text):
    t = re.sub(r"\W+", " ", text.lower()).strip()
    return int(hashlib.md5(t.encode("utf8")).hexdigest()[:15], 16)

def make_context(words, loc, window):
    # Text window around words[loc] with the abbreviation marked as <<ABBR>>.
    abbr = clean_abbr(words[loc])
    lo, hi = max(0, loc - window), min(len(words), loc + window + 1)
    return " ".join(words[lo:loc] + ["<<" + abbr + ">>"] + words[loc + 1:hi]), abbr

def trim_context(context, w):
    # Shrink an already-marked context to w words each side (used if a prompt is too long).
    ws = context.split()
    m = [i for i, x in enumerate(ws) if x.startswith("<<") and x.endswith(">>")]
    if not m:
        return context
    i = m[0]
    return " ".join(ws[max(0, i - w): i + w + 1])

def build_prompt(abbr, context):
    # THE Task 1 prompt. Used for training, evaluation and demo.py. No answer options are shown.
    return ("Expand the medical abbreviation marked with << >> in the text.\n"
            "Abbreviation: " + abbr + "\n"
            "Text: " + context + "\n"
            "Expansion:")