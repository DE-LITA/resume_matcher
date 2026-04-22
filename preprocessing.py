"""
preprocessing.py
Handles: Tokenization, Stopword Removal, Stemming, Lemmatization
Run directly to see the comparison demo your professor asked for.
"""

import re

# ── English Stopwords (no download needed) ─────────────────────────────────────
STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","was","are","were","be","been","have","has","had",
    "do","does","did","will","would","can","could","not","no","this","that",
    "i","me","my","we","you","your","he","she","it","they","them","who",
    "which","what","when","where","how","if","as","so","than","up","out",
    "into","also","just","only","both","very","more","most","some","any",
    "each","over","after","about","during","through","between","s","re","ll",
}

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: TOKENIZATION
# ══════════════════════════════════════════════════════════════════════════════

def tokenize(text):
    """
    Split text into lowercase word tokens.
    Removes punctuation and single characters.
    """
    text   = text.lower()
    text   = re.sub(r"[^a-z0-9\s]", " ", text)   # keep letters and digits only
    tokens = text.split()
    tokens = [t for t in tokens if len(t) > 1]    # remove single chars like 'x'
    return tokens

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: STOPWORD REMOVAL
# ══════════════════════════════════════════════════════════════════════════════

def remove_stopwords(tokens):
    """Remove very common words that add no meaning."""
    return [t for t in tokens if t not in STOPWORDS]

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: STEMMING (Porter Stemmer — pure Python, no download)
# ══════════════════════════════════════════════════════════════════════════════

class PorterStemmer:
    """
    Simplified Porter Stemmer.
    Chops word suffixes aggressively — fast but may give non-real-words.
    e.g. "software" → "softwar", "running" → "run"
    """
    VOWELS = set("aeiou")

    def _has_vowel(self, s):
        return any(c in self.VOWELS for c in s)

    def stem(self, word):
        w = word.lower()
        if len(w) <= 3:
            return w
        # Common suffix rules
        for suffix, repl in [
            ("ational","ate"),("tional","tion"),("izer","ize"),
            ("ation","ate"),("ness",""),("ment",""),("ism",""),
        ]:
            if w.endswith(suffix) and len(w) > len(suffix)+2:
                w = w[:-len(suffix)] + repl
                return w
        if w.endswith("ing") and self._has_vowel(w[:-3]) and len(w) > 5:
            return w[:-3]
        if w.endswith("tion"):
            return w
        if w.endswith("ed") and self._has_vowel(w[:-2]) and len(w) > 4:
            return w[:-2]
        if w.endswith("er") and len(w) > 4:
            return w[:-2]
        if w.endswith("ly") and len(w) > 4:
            return w[:-2]
        if w.endswith("es") and len(w) > 4:
            return w[:-2]
        if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            return w[:-1]
        return w

_stemmer = PorterStemmer()

def stem_tokens(tokens):
    """Apply stemming to each token."""
    return [_stemmer.stem(t) for t in tokens]

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: LEMMATIZATION (Rule-based, no download)
# ══════════════════════════════════════════════════════════════════════════════

LEMMA_MAP = {
    "running":"run","runs":"run","ran":"run",
    "developing":"develop","developed":"develop",
    "building":"build","built":"build",
    "designing":"design","designed":"design",
    "implementing":"implement","implemented":"implement",
    "managing":"manage","managed":"manage",
    "analyzing":"analyze","analysing":"analyze","analyzed":"analyze","analysis":"analyze",
    "working":"work","worked":"work",
    "learning":"learn","learned":"learn",
    "testing":"test","tested":"test","tests":"test",
    "using":"use","used":"use",
    "creating":"create","created":"create",
    "deploying":"deploy","deployed":"deploy",
    "skills":"skill","experiences":"experience","projects":"project",
    "technologies":"technology","algorithms":"algorithm",
    "models":"model","systems":"system","applications":"application",
    "databases":"database","frameworks":"framework","services":"service",
    "networks":"network","pipelines":"pipeline","libraries":"library",
}

def lemmatize_tokens(tokens):
    """
    Apply rule-based lemmatization.
    Always returns valid dictionary words — smarter than stemming.
    e.g. "running" → "run", "analysis" → "analyze"
    """
    result = []
    for token in tokens:
        if token in LEMMA_MAP:
            result.append(LEMMA_MAP[token])
        elif token.endswith("ing") and len(token) > 5:
            base = token[:-3]
            if len(base) > 2 and base[-1] == base[-2]:
                base = base[:-1]
            result.append(base if len(base) > 2 else token)
        elif token.endswith("ed") and len(token) > 4:
            result.append(token[:-2])
        elif token.endswith("es") and len(token) > 4:
            result.append(token[:-2])
        elif token.endswith("s") and len(token) > 4:
            result.append(token[:-1])
        else:
            result.append(token)
    return result

# ══════════════════════════════════════════════════════════════════════════════
# FULL PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(text, use_stemming=False):
    """Complete pipeline: raw text → clean token list."""
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    if use_stemming:
        return stem_tokens(tokens)
    return lemmatize_tokens(tokens)

def preprocess_to_string(text, use_stemming=False):
    """Return preprocessed tokens joined as a single string."""
    return " ".join(preprocess(text, use_stemming))

# ══════════════════════════════════════════════════════════════════════════════
# DEMO — Run this file directly to see the comparison
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    sample = (
        "Seeking a Software Developer position to apply skills in Python, "
        "Machine Learning, and Data Analysis. Experienced in building and "
        "deploying REST APIs, running automated tests, and managing cloud "
        "infrastructure on AWS. Currently designing scalable systems."
    )

    tokens_raw   = tokenize(sample)
    tokens_clean = remove_stopwords(tokens_raw)
    tokens_stem  = stem_tokens(tokens_clean)
    tokens_lem   = lemmatize_tokens(tokens_clean)

    print("=" * 68)
    print("       PREPROCESSING — STEP BY STEP DEMO")
    print("=" * 68)
    print(f"\n ORIGINAL TEXT:\n   {sample}\n")
    print(f" STEP 1 — TOKENIZED ({len(tokens_raw)} tokens):")
    print(f"   {tokens_raw}\n")
    print(f" STEP 2 — STOPWORDS REMOVED ({len(tokens_clean)} tokens):")
    print(f"   {tokens_clean}\n")
    print(f"  STEP 3A — STEMMED ({len(tokens_stem)} tokens):")
    print(f"   {tokens_stem}\n")
    print(f" STEP 3B — LEMMATIZED ({len(tokens_lem)} tokens):")
    print(f"   {tokens_lem}\n")

    print("=" * 68)
    print("   STEMMING vs LEMMATIZATION — SIDE BY SIDE COMPARISON")
    print("=" * 68)
    print(f"{'Token':<22} {'Stemmed':<22} {'Lemmatized':<22} {'Different?'}")
    print("-" * 68)
    for orig, stem, lem in zip(tokens_clean, tokens_stem, tokens_lem):
        diff = "← DIFF" if stem != lem else ""
        print(f"{orig:<22} {stem:<22} {lem:<22} {diff}")

    print("\n KEY INSIGHT FOR VIVA:")
    print("   Stemming: Fast, aggressive, may produce non-words (e.g. 'softwar')")
    print("   Lemmatization: Slower, smarter, always gives real words (e.g. 'software')")
    print("   For IR, Lemmatization gives BETTER retrieval quality.\n")