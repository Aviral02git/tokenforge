import json
from pathlib import Path


def load_merges(path: Path) -> list[tuple[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "byte-level-bpe":
        raise ValueError(f"unexpected format: {payload.get('format')}")
    return [tuple(pair) for pair in payload["merges"]]


def compress_ratio(text: str, token_ids: list[int]) -> float:
    raw = len(text.encode("utf-8"))
    if not token_ids:
        return 0.0
    return raw / len(token_ids)


for size in (500, 1000, 2000, 4000):
    try:
        result = benchmark(size=size, corpus="data/train.txt")
    except FileNotFoundError as exc:
        print(f"skipping {size}: {exc}")
        continue
    print(f"vocab={size:<5} bytes_per_token={result['ratio']:.2f}")


class Corpus:
    def __init__(self, path: Path, encoding: str = "utf-8") -> None:
        self.path = path
        self.text = path.read_text(encoding=encoding)

    @property
    def n_bytes(self) -> int:
        return len(self.text.encode("utf-8"))

    def words(self) -> list[str]:
        return [word for word in self.text.split() if word]
