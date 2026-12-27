import os
import shutil
import stat
from pathlib import Path


def open_directory(path: Path) -> int:
    return os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)


def confined(path: Path, root: Path) -> Path:
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid path under {root}/") from exc
    if resolved == root.absolute() or not resolved.is_relative_to(root.absolute()):
        raise ValueError(f"expected path under {root}/")
    return resolved


def check_tree(path: Path, root: Path, *, root_fd: int | None = None) -> None:
    resolved = confined(path, root)
    if root_fd is not None:
        if resolved != path.absolute():
            raise ValueError("unsafe directory")
        for _, dirs, files, fd in os.fwalk(
            path.name, dir_fd=root_fd, follow_symlinks=False, onerror=_raise
        ):
            for name in dirs + files:
                if stat.S_ISLNK(
                    os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
                ):
                    raise ValueError("cannot delete a tree containing links")
    else:
        for entry in resolved.rglob("*"):
            if entry.is_symlink():
                confined(entry, root)


def _raise(error: OSError) -> None:
    raise error


def delete_tree(root: Path, name: str) -> None:
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("invalid directory name")
    if not (
        getattr(shutil.rmtree, "avoids_symlink_attacks", False)
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "fwalk")
    ):
        raise OSError("safe directory deletion unavailable")
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError("invalid root directory")
    fd = open_directory(root)
    try:
        before = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISDIR(before.st_mode):
            raise ValueError("expected a directory")
        check_tree(root / name, root, root_fd=fd)
        if not os.path.samestat(os.fstat(fd), root.lstat()) or not os.path.samestat(
            before, os.stat(name, dir_fd=fd, follow_symlinks=False)
        ):
            raise ValueError("directory changed")
        shutil.rmtree(name, dir_fd=fd)
    finally:
        os.close(fd)
