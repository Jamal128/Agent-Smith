"""Pure-stdlib security enforcement mechanisms for the sandbox worker.

Implements the five mandatory isolation guarantees without third-party
sandboxing packages:
1. Module import allowlisting (supporting ``pkg.*`` wildcard patterns).
2. Restricted ``__builtins__`` (removing dynamic code execution primitives).
3. Filesystem path allowlisting (resolving symlinks and traversal attempts).
4. Complete outbound/inbound network blocking via PEP 578 audit hooks.
5. Process virtual memory ceiling via ``resource.setrlimit``.
"""


from __future__ import annotations

import builtins
import importlib.util
import os
import sys
import sysconfig
from typing import Any, Callable, Dict, List


_STDLIB_PATHS: tuple[str, ...] = tuple(
    os.path.realpath(p)
    for p in (sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib"))
    if p
)

_BLOCKED_BUILTINS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "breakpoint",
        "input",
        "help",
        "license",
        "credits",
        "copyright",
    }
)

_BLOCKED_EXACT_EVENTS: frozenset[str] = frozenset(
    {
        "os.system",
        "os.spawn",
        "os.posix_spawn",
        "os.exec",
        "os.fork",
        "os.forkpty",
        "os.kill",
        "os.killpg",
        "subprocess.Popen",
        "ctypes.dlopen",
        "ctypes.dlsym",
        "ctypes.cdata",
        "code.__new__",
    }
)

_BLOCKED_PREFIX_EVENTS: tuple[str, ...] = (
    "socket.",
    "urllib.",
    "ftplib.",
    "smtplib.",
    "poplib.",
    "imaplib.",
    "telnetlib.",
    "ctypes.",
)

_PATH_CHECK_EVENTS: frozenset[str] = frozenset(
    {
        "open",
        "os.open",
        "os.listdir",
        "os.scandir",
        "os.mkdir",
        "os.makedirs",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.rename",
        "os.replace",
        "os.chmod",
        "os.chown",
        "os.link",
        "os.symlink",
        "os.truncate",
        "shutil.rmtree",
        "shutil.copyfile",
        "shutil.move",
    }
)

_DUAL_PATH_EVENTS: frozenset[str] = frozenset(
    {"os.rename", "os.replace", "os.link", "os.symlink", "shutil.copyfile", "shutil.move"}
)


def is_import_authorized(module_name: str, authorized_imports: List[str]) -> bool:
    """Check whether ``module_name`` matches an entry in ``authorized_imports``.

    Supports exact matches (e.g., ``"json"``) and wildcard submodule rules
    ending in ``".*"`` (e.g., ``"collections.*"`` matches both ``"collections"``
    and ``"collections.abc"``).

    Args:
        module_name: Fully qualified Python module name being imported.
        authorized_imports: Allowlist patterns from :class:`SandboxConfig`.

    Returns:
        ``True`` if the import is permitted, ``False`` otherwise.
    """
    for entry in authorized_imports:
        if entry == module_name:
            return True
        if entry.endswith(".*"):
            prefix = entry[:-2]
            if module_name == prefix or module_name.startswith(prefix + "."):
                return True
    return False


def _is_within_roots(resolved_path: str, roots: List[str]) -> bool:
    """Return ``True`` if ``resolved_path`` equals or lies inside any root path."""
    for root in roots:
        if resolved_path == root or resolved_path.startswith(root + os.sep):
            return True
    return False


def is_path_allowed(raw_path: Any, allowed_directories: List[str]) -> bool:
    """Validate that a filesystem path resolves inside ``allowed_directories``.

    Resolves symbolic links and relative segments (``..``) via
    ``os.path.realpath`` before comparing against canonicalized allowlist roots.
    Raw file descriptor integers are rejected to prevent bypasses.

    Args:
        raw_path: Path string, bytes, ``os.PathLike``, or raw descriptor.
        allowed_directories: Permitted directory roots from :class:`SandboxConfig`.

    Returns:
        ``True`` if the resolved target path resides inside an allowed root.
    """
    if isinstance(raw_path, int):
        return False
    try:
        path_str = os.fspath(raw_path)
    except TypeError:
        return False
    if isinstance(path_str, bytes):
        path_str = path_str.decode("utf-8", errors="replace")

    resolved = os.path.realpath(os.path.abspath(path_str))
    canonical_roots = [os.path.realpath(os.path.abspath(d)) for d in allowed_directories]
    return _is_within_roots(resolved, canonical_roots)


def _build_guarded_import(authorized_imports: List[str]) -> Callable[..., Any]:
    """Create a custom ``__import__`` hook enforcing ``authorized_imports``."""
    real_import = builtins.__import__

    def _guarded_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        caller_file = ""
        try:
            caller_file = sys._getframe(1).f_code.co_filename
        except ValueError:
            pass

        resolved_caller = (
            os.path.realpath(caller_file)
            if caller_file and not caller_file.startswith("<")
            else ""
        )
        in_stdlib = bool(resolved_caller) and _is_within_roots(
            resolved_caller, list(_STDLIB_PATHS)
        )

        # Enforce allowlist on user code while letting authorized stdlib modules
        # import their own internal C/Python helpers.
        if not in_stdlib:
            if level != 0:
                raise ImportError("Relative imports are not allowed in the sandbox.")
            if not is_import_authorized(name, authorized_imports):
                raise ImportError(f"Import of '{name}' is blocked by sandbox policy.")
            if fromlist:
                for item in fromlist:
                    if item == "*":
                        continue
                    sub_name = f"{name}.{item}"
                    if not is_import_authorized(sub_name, authorized_imports):
                        try:
                            spec = importlib.util.find_spec(sub_name)
                        except (ModuleNotFoundError, ValueError):
                            spec = None
                        if spec is not None or item.startswith("_"):
                            raise ImportError(
                                f"Import of '{sub_name}' is blocked by sandbox policy."
                            )

        return real_import(name, globals, locals, fromlist, level)

    return _guarded_import


def build_safe_builtins(
    authorized_imports: List[str], allowed_directories: List[str]
) -> Dict[str, Any]:
    """Build a restricted ``__builtins__`` dictionary for sandbox execution.

    Removes dangerous code-execution builtins (``eval``, ``exec``, ``compile``,
    etc.) and wraps ``__import__`` and ``open`` with allowlist guards.

    Args:
        authorized_imports: Allowed module patterns.
        allowed_directories: Allowed filesystem directory roots.

    Returns:
        Dictionary suitable for ``namespace["__builtins__"]``.
    """
    safe: Dict[str, Any] = {
        key: val for key, val in vars(builtins).items() if key not in _BLOCKED_BUILTINS
    }
    safe["__import__"] = _build_guarded_import(authorized_imports)

    real_open = builtins.open

    def _guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if not is_path_allowed(file, allowed_directories):
            raise PermissionError(f"File access denied for path: {file!r}")
        return real_open(file, *args, **kwargs)

    safe["open"] = _guarded_open
    return safe


def apply_memory_limit(max_memory_mb: int) -> None:
    """Enforce a hard virtual memory cap on the current worker process.

    Uses ``resource.setrlimit(resource.RLIMIT_AS, ...)`` on POSIX systems.

    Args:
        max_memory_mb: Maximum allowed address space in megabytes.
    """
    try:
        import resource

        limit_bytes = max_memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except (ImportError, ValueError, OSError):
        pass


def install_audit_hook(allowed_directories: List[str]) -> None:
    """Install a CPython PEP 578 audit hook blocking network, subprocesses, and unauthorized paths.

    Note: ``sys.addaudithook`` cannot be removed once registered, providing
    interpreter-level enforcement even if sandboxed code accesses internal
    references on authorized modules.

    Args:
        allowed_directories: Permitted directory roots for filesystem operations.
    """
    in_audit = False
    stdlib_roots = list(_STDLIB_PATHS)

    def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
        nonlocal in_audit
        if in_audit:
            return
        in_audit = True
        try:
            if event in _BLOCKED_EXACT_EVENTS or event.startswith(_BLOCKED_PREFIX_EVENTS):
                raise PermissionError(f"Operation '{event}' is forbidden in the sandbox.")

            if event == "sys._getframe":
                try:
                    if sys._getframe(1).f_code.co_filename == "<sandbox>":
                        raise PermissionError("Frame inspection is forbidden in the sandbox.")
                except ValueError:
                    pass

            if event in _PATH_CHECK_EVENTS and args:
                targets = [args[0]]
                if event in _DUAL_PATH_EVENTS and len(args) > 1:
                    targets.append(args[1])

                for target in targets:
                    if target == "<sandbox>":
                        continue
                    if is_path_allowed(target, allowed_directories):
                        continue
                    # Permit CPython itself to load .py/.pyc files from stdlib directories
                    if event == "open" and is_path_allowed(target, stdlib_roots):
                        continue
                    raise PermissionError(f"File system access denied for path: {target!r}")
        finally:
            in_audit = False

    sys.addaudithook(_audit_hook)
