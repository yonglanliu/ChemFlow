"""Talk to a running PyMOL session over its built-in XML-RPC server.

ChemFlow Studio used to embed a 3Dmol.js canvas in a QtWebEngine page. That gave a picture
but not a tool: no selections, no measurements, no alignment, no session to save. This
module replaces it by driving the real thing.

The key design choice is **one persistent session**. PyMOL started with ``-R`` listens on
port 9123, so instead of spawning ``pymol pose.sdf`` per click (a new window each time, your
orientation lost) ChemFlow connects to the session that is already open and loads into it.
Poses therefore accumulate, which is the point: you can align two of them, colour them
apart, and keep looking at the same pocket from the same angle while you click through a
results table.

Both PyMOL editions work. The open-source build (``chemflow pymol-env install``) and the
licensed Incentive build both support ``-R``; which one gets used is recorded in
``~/.config/chemflow/pymol.yaml`` and resolved by :func:`find_pymol`.

Nothing here imports PyMOL itself — it is a plain XML-RPC client over stdlib, so it is safe
to import from the desktop (which runs in the ``chemflow`` env, not the ``pymol`` one).
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_PORT = 9123
_CONFIG_FILE = Path.home() / ".config" / "chemflow" / "pymol.yaml"

# Common install locations for the licensed (Schrodinger/Incentive) build, checked only
# when nothing has been configured and `pymol` is not on PATH.
_LICENSED_HINTS = (
    "/Applications/PyMOL.app/Contents/MacOS/PyMOL",
    "/opt/schrodinger/pymol/pymol",
    "/usr/local/bin/pymol",
)


class PymolError(RuntimeError):
    """PyMOL could not be found, started, or talked to."""


# --------------------------------------------------------------------------- locate


def recorded() -> dict:
    """Contents of ``~/.config/chemflow/pymol.yaml`` (stdlib parse of a few keys)."""
    out: dict = {}
    try:
        text = _CONFIG_FILE.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        m = re.match(r'\s*(binary|edition|port)\s*:\s*"?([^"#]+?)"?\s*(#.*)?$', line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def write_location(binary: str, edition: str, port: int = DEFAULT_PORT) -> Path:
    _CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    _CONFIG_FILE.write_text(
        "# written by `chemflow pymol-env install`\n"
        f'binary: "{binary}"\n'
        f'edition: "{edition}"\n'
        f"port: {int(port)}\n", encoding="utf-8")
    return _CONFIG_FILE


def _sibling_pymol() -> str | None:
    """``<conda envs>/pymol/bin/pymol`` next to the running interpreter's env."""
    parts = os.path.abspath(sys.executable).split(os.sep)
    if "envs" not in parts:
        return None
    root = os.sep.join(parts[: len(parts) - 1 - parts[::-1].index("envs") + 1])
    for name in ("pymol/bin/pymol", "pymol/bin/pymol.exe"):
        candidate = os.path.join(root, *name.split("/"))
        if os.path.isfile(candidate):
            return candidate
    return None


def resolve_executable(path: str | Path | None) -> str | None:
    """Turn whatever the user pointed at into an actual PyMOL executable.

    A file picker on macOS selects ``PyMOL.app`` as a unit — you cannot normally descend
    into the bundle — so a path chosen by Browse is frequently a directory rather than the
    binary. Rather than rejecting it, resolve the common shapes:

      ``.../PyMOL.app``        -> ``.../PyMOL.app/Contents/MacOS/PyMOL``
      ``.../somedir``          -> ``.../somedir/bin/pymol`` or ``.../somedir/pymol``
      an executable file       -> itself
    """
    if not path:
        return None
    p = Path(str(path)).expanduser()
    if p.is_file():
        return str(p)
    if not p.is_dir():
        return None
    if p.suffix == ".app":
        macos = p / "Contents" / "MacOS"
        named = macos / p.stem          # PyMOL.app -> Contents/MacOS/PyMOL
        if named.is_file():
            return str(named)
        if macos.is_dir():
            for child in sorted(macos.iterdir()):
                if child.is_file() and os.access(child, os.X_OK):
                    return str(child)
        return None
    for candidate in (p / "bin" / "pymol", p / "pymol", p / "bin" / "PyMOL"):
        if candidate.is_file():
            return str(candidate)
    return None


def find_pymol(preferred: str | None = None) -> str | None:
    """Absolute path of the PyMOL executable to use, or ``None``.

    Order: an explicit argument, ``$CHEMFLOW_PYMOL``, the recorded install (which is how a
    licensed build is registered), a sibling ``pymol`` conda env, ``PATH``, then the usual
    Schrodinger locations. A configured path always wins, so registering a licensed build
    is enough to keep ChemFlow off the open-source one. Each candidate is passed through
    :func:`resolve_executable`, so an app bundle or an install folder works as well as the
    binary itself.
    """
    for candidate in (preferred, os.environ.get("CHEMFLOW_PYMOL"), recorded().get("binary")):
        resolved = resolve_executable(candidate)
        if resolved:
            return resolved
    sibling = _sibling_pymol()
    if sibling:
        return sibling
    found = shutil.which("pymol")
    if found:
        return found
    return next((r for h in _LICENSED_HINTS for r in [resolve_executable(h)] if r), None)


def configured_port() -> int:
    try:
        return int(recorded().get("port") or DEFAULT_PORT)
    except (TypeError, ValueError):
        return DEFAULT_PORT


# --------------------------------------------------------------------------- session


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.4) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def connect(port: int | None = None):
    """An XML-RPC proxy to the session, without checking that it answers."""
    import xmlrpc.client

    port = port or configured_port()
    return xmlrpc.client.ServerProxy(f"http://127.0.0.1:{port}", allow_none=True)


def is_running(port: int | None = None) -> bool:
    """True when a PyMOL XML-RPC session is live on ``port``.

    Checks the socket first (cheap, and distinguishes "nothing there" from "something that
    is not PyMOL"), then makes a harmless call so a stale port owned by another process
    does not look like a session.
    """
    port = port or configured_port()
    if not _port_open(port):
        return False
    try:
        connect(port).do("")        # no-op command; raises if this is not PyMOL
        return True
    except Exception:
        return False


def launch(binary: str | None = None, port: int | None = None,
           wait: float = 25.0) -> "object":
    """Start ``pymol -R`` and return a proxy once it answers.

    ``-R`` is what makes the session scriptable. We poll rather than sleep a fixed amount
    because PyMOL's start-up time varies a lot between a laptop and a forwarded X11
    session.
    """
    port = port or configured_port()
    exe = find_pymol(binary)
    if not exe:
        raise PymolError(
            "PyMOL was not found. Install the open-source build with "
            "`chemflow pymol-env install`, or register a licensed one with "
            "`chemflow pymol-env install --edition licensed --pymol /path/to/pymol`.")
    command = [exe, "-R"]
    if port != DEFAULT_PORT:
        # PyMOL reads the RPC port from this variable; -R itself takes no port argument.
        env = {**os.environ, "PYMOL_RPCPORT": str(port)}
    else:
        env = dict(os.environ)
    try:
        subprocess.Popen(command, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise PymolError(f"could not start PyMOL ({exe}): {exc}") from exc

    deadline = time.time() + wait
    while time.time() < deadline:
        if is_running(port):
            return connect(port)
        time.sleep(0.5)
    raise PymolError(
        f"PyMOL was started ({exe}) but no XML-RPC session answered on port {port} within "
        f"{wait:.0f}s. On a remote machine PyMOL needs a display — use `ssh -X` or a VNC "
        f"desktop. Check for an error by running `{exe} -R` in a terminal.")


def ensure_session(binary: str | None = None, port: int | None = None):
    """Proxy to the running session, starting one if needed."""
    port = port or configured_port()
    if is_running(port):
        return connect(port)
    return launch(binary, port)


def stop(port: int | None = None) -> bool:
    """Ask the session to quit. Returns False if nothing was running."""
    port = port or configured_port()
    if not is_running(port):
        return False
    try:
        connect(port).do("quit")
    except Exception:
        pass                      # quitting kills the server mid-call; that is expected
    return True


# --------------------------------------------------------------------------- loading


_STYLE_POLYMER = """
hide everything
show cartoon, polymer
color {polymer_color}, polymer
set cartoon_side_chain_helper, 1
set stick_radius, 0.15
"""

# Sticks are driven by the `organic` selection, not by which file came from where: a
# Boltz-2 / Chai-1 result is ONE file holding protein AND ligand, so keying off the object
# name would put sticks on the whole protein. `organic` picks out the small molecule in
# both that case and the ligand-only DiffDock/GNINA case.
_STYLE_LIGAND = """
show sticks, organic
util.cnc("organic")
show sticks, byres (polymer within {contact_radius} of organic) and not (name C+N+O)
"""

POLYMER_COLOR = "grey70"
CONTACT_RADIUS = 5.0


def _count_atoms(server, selection: str) -> int:
    try:
        return int(server.count_atoms(selection) or 0)
    except Exception:
        # Older/odd builds may not export count_atoms over RPC. Returning -1 means
        # "unknown", and the caller then styles ligands optimistically rather than
        # silently dropping them.
        return -1


def apply_style(server, *, polymer_color: str = POLYMER_COLOR,
                contact_radius: float = CONTACT_RADIUS) -> tuple[bool, bool]:
    """Apply the standard representation. Returns ``(has_polymer, has_ligand)``.

    Polymer is always cartoon in ``polymer_color``. Sticks are shown **only when a ligand
    is actually present** (``organic``): an apo receptor stays a clean cartoon instead of
    sprouting side chains around nothing.
    """
    n_polymer = _count_atoms(server, "polymer")
    n_organic = _count_atoms(server, "organic")
    has_polymer = n_polymer != 0          # -1 (unknown) counts as present
    has_ligand = n_organic != 0

    server.do(_STYLE_POLYMER.format(polymer_color=polymer_color))
    if has_ligand:
        server.do(_STYLE_LIGAND.format(contact_radius=f"{float(contact_radius):g}"))
    return has_polymer, has_ligand


def _object_name(path: Path, prefix: str = "") -> str:
    """A PyMOL object name: safe characters only, and never starting with a digit."""
    stem = re.sub(r"[^A-Za-z0-9_]", "_", Path(path).stem)[:40] or "obj"
    if stem[0].isdigit():
        stem = f"o_{stem}"
    return f"{prefix}{stem}" if prefix else stem


def _load(server, path: Path, name: str) -> None:
    """Load one file, preferring the typed API call over a command string.

    ``cmd.load`` exposed over XML-RPC takes real arguments, so a path containing a comma or
    a space cannot be misparsed. The ``do()`` form is only a fallback for older builds that
    do not export ``load``.
    """
    try:
        server.load(str(path), name)
    except Exception:
        server.do(f'load "{path}", {name}')


def show_pose(pose: str | Path | None = None,
              receptor: str | Path | None = None,
              trajectory: str | Path | None = None,
              *, port: int | None = None, binary: str | None = None,
              reset: bool = False, label: str = "") -> list[str]:
    """Load a docked pose (and its receptor) into the live PyMOL session.

    Returns human-readable notes for the caller's status line. ``reset`` clears the session
    first; leaving it off is what lets you stack several poses for comparison, which is the
    main reason for using PyMOL over the old embedded canvas.

    The receptor is loaded once per session: re-loading the same file for every pose would
    pile up identical copies and slow the session down. The pose itself always gets a fresh
    object, suffixed when a name is already taken.
    """
    server = ensure_session(binary, port)
    notes: list[str] = []

    if reset:
        server.do("delete all")

    try:
        existing = set(server.get_names("objects") or [])
    except Exception:
        existing = set()

    if receptor:
        receptor_path = Path(receptor).expanduser().resolve()
        if not receptor_path.is_file():
            notes.append(f"receptor not found: {receptor_path}")
            receptor_name = ""
        else:
            receptor_name = _object_name(receptor_path, "rec_")
            if receptor_name in existing:
                notes.append("receptor already loaded — reused.")
            else:
                _load(server, receptor_path, receptor_name)
    else:
        receptor_name = ""

    ligand_name = ""
    if pose:
        pose_path = Path(pose).expanduser().resolve()
        if not pose_path.is_file():
            notes.append(f"pose not found: {pose_path}")
        else:
            ligand_name = _object_name(pose_path, "pose_")
            if label:
                ligand_name = f"{ligand_name}_{re.sub(r'[^A-Za-z0-9_]', '_', label)}"[:60]
            n = 2
            base = ligand_name
            while ligand_name in existing:      # keep previous poses, don't overwrite
                ligand_name = f"{base}_{n}"
                n += 1
            _load(server, pose_path, ligand_name)

    if trajectory:
        traj_path = Path(trajectory).expanduser().resolve()
        if traj_path.is_file():
            traj_name = _object_name(traj_path, "traj_")
            _load(server, traj_path, traj_name)
            # A multi-frame PDB arrives as states; hand it to PyMOL's movie controls so the
            # play/stop buttons in the GUI step through the docking trajectory.
            server.do(f"set all_states, off\nmset 1 x{_states(server, traj_name)}")
            server.do("mplay")
            notes.append(f"trajectory loaded as '{traj_name}' — use PyMOL's movie controls.")

    # Styling only makes sense once something is loaded.
    if ligand_name or receptor_name:
        _has_polymer, has_ligand = apply_style(server)
        # Frame the newly loaded pose if it has a small molecule; otherwise fall back to
        # whatever is there, so an apo receptor still gets a sensible view.
        if ligand_name and has_ligand and _count_atoms(server, f"{ligand_name} and organic") != 0:
            target = f"{ligand_name} and organic"
        elif has_ligand:
            target = "organic"
        else:
            target = ligand_name or receptor_name
        server.do(f"orient {target}")
        server.do(f"zoom {target}, 5")
        if not has_ligand:
            notes.append("no ligand (organic) found — showing cartoon only, no sticks.")
        notes.append(f"loaded into PyMOL as '{ligand_name or receptor_name}'.")
    return notes


def _states(server, name: str) -> int:
    try:
        return int(server.count_states(name) or 1)
    except Exception:
        return 1


def session_status(port: int | None = None) -> tuple[bool, str]:
    """``(running, one-line message)`` for a status label."""
    port = port or configured_port()
    exe = find_pymol()
    if is_running(port):
        return True, f"PyMOL session live on port {port}" + (f" — {exe}" if exe else "")
    if not exe:
        return False, ("PyMOL not found — install it from the Environments page "
                       "('PyMOL — interactive viewer'), or register a licensed build.")
    return False, f"PyMOL not running (will start {exe} on demand)"
