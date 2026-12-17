"""Locate the GNINA install (own conda env + static binary).

Thin counterpart to :mod:`chemflow.desktop.diffdock_env`, but simpler: GNINA is a single
executable rather than an env + repo, so all the desktop needs is the path of the wrapper
that ``chemflow install gnina`` recorded. The actual run happens in
:mod:`alchemfold.gnina.engine`, which resolves it the same way.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def _recorded() -> dict:
    from chemflow.tools_config import _recorded_gnina

    return _recorded_gnina()


def find_gnina_binary() -> str | None:
    """Path of the gnina wrapper/binary, or ``None`` if GNINA is not installed."""
    recorded = _recorded()
    for candidate in (os.environ.get("CHEMFLOW_GNINA_BINARY"), recorded.get("binary")):
        if candidate and Path(candidate).expanduser().is_file():
            return str(Path(candidate).expanduser())
    bases = [os.environ.get("CHEMFLOW_GNINA_DIR"), recorded.get("dir")]
    for parent in Path(__file__).resolve().parents:
        if (parent / "env" / "environment-gnina.yaml").is_file():
            bases.append(str(parent / "gnina"))
            break
    for base in bases:
        if base and (Path(base).expanduser() / "gnina").is_file():
            return str(Path(base).expanduser() / "gnina")
    return shutil.which("gnina")


def gnina_version(binary: str, timeout: int = 20) -> str:
    """First line of ``gnina --version``, or an empty string if it will not run."""
    try:
        proc = subprocess.run([binary, "--version"], capture_output=True, text=True,
                              timeout=timeout)
    except Exception:
        return ""
    lines = [ln.strip() for ln in (proc.stdout or proc.stderr or "").splitlines() if ln.strip()]
    return next((ln for ln in lines if "gnina" in ln.lower()), lines[-1] if lines else "")


def gnina_status() -> tuple[bool, str]:
    """``(installed, one-line message)`` for the AI docking page."""
    binary = find_gnina_binary()
    if not binary:
        return False, ("GNINA not found. Install it on the Environments page "
                       "(card 'GNINA — CNN docking'). On an HPC cluster tick "
                       "'Container' there.")
    version = gnina_version(binary)
    # A startup failure goes to stderr, so it arrives here looking like a version string.
    # Detect it explicitly, or the page would report the error as the installed version.
    try:
        from chemflow.cli.installation.gnina_env import glibc_too_old, missing_library

        need, lib = glibc_too_old(version), missing_library(version)
    except Exception:
        need = lib = None
    if need:
        return False, (
            f"GNINA cannot start: the binary needs glibc {need}, which is newer than "
            "this host's. That cannot be fixed with libraries — re-install from the "
            "Environments page with 'Container' ticked (the image brings its own glibc).")
    if lib:
        return False, (
            f"GNINA cannot start: {lib} is missing. Re-run Install on the Environments "
            "page (the 2 GB download is not repeated).")
    if not version or "FAILED" in version:
        return False, (f"GNINA found at {binary} but it did not run. Re-install from the "
                       "Environments page, or check the path.")
    edition = _recorded().get("edition", "binary")
    suffix = " (container)" if edition == "container" else ""
    return True, f"GNINA found{suffix} — {version} | {binary}"
