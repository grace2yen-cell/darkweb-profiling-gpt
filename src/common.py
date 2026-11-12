# 공통 유틸(마스킹/스니펫)

import re

_MASKS = [
    (re.compile(r'https?://\S+'), '<URL>'),
    (re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b'), '<IP>'),
    (re.compile(r'(?:0x)?[a-fA-F0-9]{32,}'), '<WALLET>'),
    (re.compile(r'-----BEGIN PGP.*?END PGP.*?-----', re.S), '<PGP>')
]

def mask_text(t: str) -> str:
    t = t or ""
    for pat, rep in _MASKS:
        t = pat.sub(rep, t)
    return t

def to_snippets(text: str, K: int = 3, min_words=120, max_words=200):
    words = (text or "").split()
    if not words: return []
    chunks = []
    step = max(1, len(words)//K)
    for i in range(0, len(words), step):
        seg = words[i:i+max_words]
        if len(seg) < min_words: continue
        chunks.append(" ".join(seg))
        if len(chunks) >= K: break
    return chunks or [" ".join(words[:max_words])]
