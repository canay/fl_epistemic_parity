"""Regenerate the SHA-256 manifest for the public replication package."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checksums.sha256"

# (directory, glob patterns) included in the manifest.
SCOPE = [
    (".", ["README.md", "LICENSE", "DATA_LICENSES.md", "DATA_REACQUISITION.md",
           "PROVENANCE.md", "CITATION.cff", "requirements-lock.txt"]),
    ("code", ["*.py", "*.sh"]),
    ("data", ["*.npz", "*.json"]),
    ("figures", ["**/*.png", "**/*.pdf", "**/*.jpeg"]),
    ("results", ["**/*.csv", "**/*.json", "**/*.txt"]),
]
EXCLUDE_PARTS = {"__pycache__", ".git", ".venv", "raw",
                 "image_extension_cache_cifar", "image_extension_cache_digits"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    files: set[Path] = set()
    for sub, patterns in SCOPE:
        base = ROOT / sub
        for pat in patterns:
            for p in base.glob(pat):
                if p.is_file() and not (set(p.relative_to(ROOT).parts) & EXCLUDE_PARTS):
                    files.add(p)
    rows = []
    for p in sorted(files, key=lambda x: str(x.relative_to(ROOT)).replace("/", "\\")):
        rel = str(p.relative_to(ROOT)).replace("/", "\\")
        rows.append(f"{sha256(p)}  {rel}")
    OUT.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {OUT} with {len(rows)} entries")


if __name__ == "__main__":
    main()
