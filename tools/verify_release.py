"""Read-only exact inventory and digest check. Ignore the top-level Git metadata."""
import hashlib
import json
from pathlib import Path, PurePosixPath


def unique(entries):
    if len(dict(entries)) != len(entries):
        raise ValueError("duplicate manifest keys")
    return dict(entries)


def inventory():
    root = Path(__file__).resolve().parents[1]
    manifest_file = root / "manifest.json"
    if manifest_file.is_symlink():
        raise ValueError("manifest link")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("invalid manifest")
    for name, digest in manifest.items():
        part = PurePosixPath(name)
        if (not name or part.is_absolute() or ".." in part.parts or "\\" in name
                or ":" in name or name == "manifest.json" or name != part.as_posix()
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("invalid manifest entry: " + name)
    actual = set()
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if relative.parts[0] == ".git":
            continue
        if path.is_symlink():
            raise ValueError("symlink: " + relative.as_posix())
        if path.is_file():
            actual.add(relative.as_posix())
    if actual != set(manifest) | {"manifest.json"}:
        raise ValueError("file inventory differs from manifest")
    for name, digest in manifest.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("changed file: " + name)
    return {"verified": len(manifest), "files_including_manifest": len(actual),
            "scope": "exact file inventory excluding .git"}


if __name__ == "__main__":
    try:
        print(json.dumps(inventory(), sort_keys=True))
    except (OSError, ValueError) as error:
        raise SystemExit("STOP " + str(error))
