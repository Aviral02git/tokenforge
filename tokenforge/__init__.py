"""tokenforge: a byte-level BPE tokenizer trained for Indian languages.

    from tokenforge import Tokenizer

    tok = Tokenizer.from_pretrained()
    ids = tok.encode("yaar ye kaam ho gya, नमस्ते दुनिया")
    tok.decode(ids)

``Tokenizer`` is the class; ``ByteLevelBPE`` is the same class under its
original name.
"""

from .tokenizer import ByteLevelBPE, Tokenizer

__version__ = "0.3.0"
__all__ = ["Tokenizer", "ByteLevelBPE", "__version__"]
