import re

TOKEN_RE = re.compile(r"[a-z0-9']+")

def tokenize(text: str) -> list[str]:
    normalized = text.lower().replace("’", "'")
    tokens = TOKEN_RE.findall(normalized)
    return tokens if tokens else ["<unk>"]