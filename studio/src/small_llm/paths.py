from pathlib import Path


def confined(path: Path, root: Path) -> Path:
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid path under {root}/") from exc
    if resolved == root.absolute() or not resolved.is_relative_to(root.absolute()):
        raise ValueError(f"expected path under {root}/")
    return resolved
