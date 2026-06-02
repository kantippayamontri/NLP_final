import spacy

# ---------------------------------------------------------------------------
# Lazy spaCy model loader.
# ``en_core_web_sm`` is the small English pipeline: tokenizer, POS tagger,
# dependency parser, lemmatizer.  It is downloaded once at first call and
# then cached in the module-level ``_NLP`` singleton.
# ---------------------------------------------------------------------------

_NLP = None


def get_nlp():
    """Return the cached spaCy ``Language`` pipeline, loading it on first call.

    The model must be installed beforehand:
        python -m spacy download en_core_web_sm
    """
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm")
    return _NLP


def parse_text(text: str):
    """Tokenize, POS-tag, and dependency-parse a single English sentence.

    Returns a spaCy ``Doc`` object that downstream functions (notably
    ``dep_to_logic``) walk to extract semantic roles.
    """
    return get_nlp()(text)
