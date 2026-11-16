"""``chemflow gnina-env`` — install GNINA (CNN docking) in its OWN conda env.

GNINA is a fork of smina / AutoDock Vina that adds convolutional-neural-network scoring.
Upstream does **not** publish a conda or PyPI package: the recommended install is a single
PRE-BUILT STATIC BINARY (~2 GB, the CNN weights are baked in). So this command does two
things, in this order::

    chemflow gnina-env install                     # 1) conda env  2) download the binary
    chemflow gnina-env install --dir /data/gnina   # keep the 2 GB binary off the HOME quota
    chemflow gnina-env install --version 1.3       # a different release
    chemflow gnina-env install --url <direct url>  # a binary you host yourself / air-gapped
    chemflow gnina-env install --binary ./gnina    # use a binary you already downloaded
    chemflow gnina-env install --dry-run           # print the steps only
    chemflow gnina-env status                      # binary, version, cuDNN, GPU
    chemflow gnina-env gpu-test [--dock]           # GPU visible? (+ a tiny real docking)

Why an env at all, when the binary is static? Two reasons:

1. **cuDNN 9.** The v1.3.x build links ``libcudnn.so.9``. On a cluster that still ships
   cuDNN 8 the binary will not even start. The env installs cuDNN 9 in user space, and the
   wrapper written by this command puts the env's ``lib/`` on ``LD_LIBRARY_PATH`` *for
   GNINA only* — the system and your other tools are untouched.
2. **Ligand prep.** GNINA needs 3D ligands (SDF/MOL2/PDBQT); a library of SMILES has to be
   embedded and protonated first. The env carries RDKit + Open Babel for that.

The install is recorded in ``~/.config/chemflow/gnina.yaml`` (keys ``dir``, ``binary``,
``python``). ``$CHEMFLOW_GNINA_BINARY`` / ``$CHEMFLOW_GNINA_DIR`` override it, and a config
can always set ``gnina_binary`` explicitly.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

_DEFAULT_ENV = "gnina"
_DEFAULT_VERSION = "1.3.3"
_DEFAULT_CUDA = "12.8"
_RELEASE_URL = "https://github.com/gnina/gnina/releases/download/v{version}/{asset}"
_CONFIG_FILE = Path.home() / ".config" / "chemflow" / "gnina.yaml"

# Release asset naming changed: <=1.3 shipped a plain `gnina`, 1.3.3 ships
# `gnina.cuda12.8.static`. Try the CUDA-tagged name first, then the plain one.
def asset_candidates(version: str, cuda: str | None) -> list[str]:
    names = []
    if cuda:
        names.append(f"gnina.cuda{cuda}.static")
    names.append("gnina")
    # de-duplicate, keep order
    return list(dict.fromkeys(names))


def default_dir() -> Path:
    """Where the binary goes: $CHEMFLOW_GNINA_DIR, else ``<ChemFlow root>/gnina``.

    A sibling of ``src/`` (like DiffDock/ and REINVENT4/), so a 2 GB file does not land on
    a small HOME quota by default.
    """
    env = os.environ.get("CHEMFLOW_GNINA_DIR", "").strip()
    return Path(env).expanduser() if env else _repo_root() / "gnina"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "env" / "environment-gnina.yaml").is_file():
            return parent
    return here.parents[3]


def _conda_tool(prefer_mamba: bool = True) -> str | None:
    order = ("mamba", "conda") if prefer_mamba else ("conda", "mamba")
    for tool in order:
        if shutil.which(tool):
            return tool
    return None


def _env_exists(tool: str, env: str) -> bool:
    return subprocess.run([tool, "run", "-n", env, "python", "-c", ""],
                          capture_output=True).returncode == 0


def _env_prefix(tool: str, env: str) -> str | None:
    """CONDA_PREFIX of ``env`` (where lib/ and bin/ live)."""
    proc = subprocess.run([tool, "run", "-n", env, "python", "-c",
                           "import sys,os;print(sys.prefix)"],
                          capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return lines[-1].strip() if proc.returncode == 0 and lines else None


def _env_python(tool: str, env: str) -> str | None:
    proc = subprocess.run([tool, "run", "-n", env, "python", "-c",
                           "import sys;print(sys.executable)"],
                          capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return lines[-1].strip() if proc.returncode == 0 and lines else None


def env_commands(env: str, yaml_path: str, *, tool: str, exists: bool) -> list[list[str]]:
    if exists:
        return [[tool, "env", "update", "-n", env, "-f", yaml_path]]
    return [[tool, "env", "create", "-y", "-n", env, "-f", yaml_path]]


# --------------------------------------------------------------------------- download


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def download(url: str, dest: Path, *, quiet: bool = False) -> None:
    """Stream ``url`` to ``dest``, resuming a partial ``dest.part`` if one is there.

    The GNINA binary is ~2 GB, so an interrupted download is common on a flaky login node.
    We write to ``<dest>.part`` and only rename on success, which also makes the whole
    install idempotent: a finished binary is never re-downloaded.
    """
    import urllib.error
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.is_file() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "chemflow-gnina-env"})
    if have:
        # HTTP/1.1 range resume — GitHub release assets support it.
        request.add_header("Range", f"bytes={have}-")
    try:
        response = urllib.request.urlopen(request)
    except urllib.error.HTTPError as exc:
        if have and exc.code == 416:      # Range past EOF -> we already have it all
            part.rename(dest)
            return
        if have:
            # The server refused the range; start over rather than corrupt the file.
            part.unlink(missing_ok=True)
            have = 0
            response = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "chemflow-gnina-env"}))
        else:
            raise
    mode = "ab" if have and response.status == 206 else "wb"
    if mode == "wb":
        have = 0
    total = int(response.headers.get("Content-Length") or 0) + have
    done = have
    with open(part, mode) as fh:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if not quiet and total:
                pct = 100 * done / total
                print(f"\r  {_human(done)} / {_human(total)}  ({pct:5.1f}%)",
                      end="", file=sys.stderr, flush=True)
    if not quiet:
        print(file=sys.stderr)
    if total and done < total:
        raise OSError(f"download truncated: got {done} of {total} bytes from {url}")
    part.rename(dest)


def _make_executable(path: Path) -> None:
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


WRAPPER = """\
#!/bin/sh
# Written by `chemflow gnina-env install` — do not edit.
#
# The GNINA "static" binary still dynamically links the CUDA runtime (libcudart.so.12)
# and cuDNN (libcudnn.so.9). Many clusters ship neither at those versions, so we prepend
# THIS conda env's library directories to LD_LIBRARY_PATH for gnina ONLY. Exporting them
# globally would break other CUDA tools, which is why ChemFlow always invokes the wrapper
# rather than the raw binary.
GNINA_ENV_PREFIX="{env_prefix}"
for d in "$GNINA_ENV_PREFIX/lib" "$GNINA_ENV_PREFIX/lib64" \\
         "$GNINA_ENV_PREFIX/targets/x86_64-linux/lib"; do
    if [ -d "$d" ]; then
        LD_LIBRARY_PATH="$d${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
    fi
done
export LD_LIBRARY_PATH
exec "{binary}" "$@"
"""


def write_wrapper(path: Path, binary: Path, env_prefix: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(WRAPPER.format(env_prefix=env_prefix, binary=binary), encoding="utf-8")
    _make_executable(path)
    return path


_MISSING_LIB = re.compile(r"error while loading shared libraries:\s*(\S+?):")


def missing_library(text: str) -> str | None:
    """The shared library named in a dynamic-linker failure, if that is what this is."""
    m = _MISSING_LIB.search(text or "")
    return m.group(1) if m else None


def write_location(install_dir: Path, binary: Path, python: str | None,
                   edition: str = "binary") -> Path:
    _CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    text = ("# written by `chemflow gnina-env install`\n"
            f'dir: "{install_dir}"\n'
            f'binary: "{binary}"\n'
            f'edition: "{edition}"\n')
    if python:
        text += f'python: "{python}"\n'
    _CONFIG_FILE.write_text(text, encoding="utf-8")
    return _CONFIG_FILE


def read_location() -> dict:
    """Recorded GNINA location (pure-stdlib parse of the small key/value file)."""
    out: dict = {}
    try:
        for line in _CONFIG_FILE.read_text(encoding="utf-8").splitlines():
            m = re.match(r'\s*(dir|binary|python|edition)\s*:\s*"?([^"#]+?)"?\s*(#.*)?$', line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    except OSError:
        pass
    return out


# --------------------------------------------------------------------------- commands


CONTAINER_WRAPPER = """\
#!/bin/sh
# Written by `chemflow gnina-env install --edition container` — do not edit.
#
# GNINA runs inside a container here because the upstream release binary is built on
# Ubuntu 22.04 (glibc 2.35) and glibc is FORWARD-compatible only: on a RHEL/Rocky host
# with glibc 2.28/2.34 the dynamic loader rejects it before main, and no LD_LIBRARY_PATH
# or conda package can fix that. The container brings its own glibc, CUDA runtime and
# cuDNN, so the host only has to provide the GPU driver (--nv).
#
# Everything downstream of this script is unchanged: ChemFlow still just runs `gnina`.
#
# --no-home: do NOT mount $HOME into the container. GNINA does not need it, and on a
# quota'd cluster an accidental write there is exactly what we are avoiding. The working
# directory is bound explicitly below, so relative paths still work.
CONTAINER="{runtime}"
IMAGE="{image}"
set -- "$@"
BINDS=""
for d in {binds}; do
    [ -d "$d" ] && BINDS="$BINDS --bind $d"
done
# Always expose the directory the run happens in, so relative input/output paths work.
[ -d "$PWD" ] && BINDS="$BINDS --bind $PWD"
exec "$CONTAINER" exec --nv --no-home $BINDS "$IMAGE" gnina "$@"
"""

# Host directories worth exposing inside the container when they exist. Apptainer binds
# $HOME and /tmp itself; these are the shared filesystems typical of an HPC site.
_DEFAULT_BINDS = ("/data", "/vf", "/scratch", "/lscratch", "/fdb", "/gpfs", "/gs1")


def _container_runtime(preferred: str | None = None) -> str | None:
    for tool in ([preferred] if preferred else []) + ["apptainer", "singularity"]:
        if tool and shutil.which(tool):
            return shutil.which(tool)
    return None


def write_container_wrapper(path: Path, runtime: str, image: Path,
                            binds=_DEFAULT_BINDS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        CONTAINER_WRAPPER.format(runtime=runtime, image=image,
                                 binds=" ".join(f'"{b}"' for b in binds)),
        encoding="utf-8")
    _make_executable(path)
    return path


def _run_streaming(command: list[str], env: dict | None = None,
                   tail_chars: int = 4000) -> tuple[int, str]:
    """Run ``command``, echoing its output LIVE, and return ``(returncode, tail)``.

    A multi-GB ``apptainer pull`` must show its progress bar as it goes — capturing the
    output instead makes a working download look like a hung process. But the tail is
    still needed afterwards to tell "disk quota exceeded" from any other failure, so we
    forward every chunk immediately and keep only the last few KB.

    Reads with ``os.read`` rather than line iteration because progress bars are written
    with carriage returns and no newlines; line buffering would hold them back.
    """
    proc = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    tail = ""
    try:
        fd = proc.stdout.fileno()
        while True:
            chunk = os.read(fd, 4096)        # returns as soon as anything is available
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            sys.stdout.write(text)
            sys.stdout.flush()
            tail = (tail + text)[-tail_chars:]
    finally:
        proc.stdout.close()
        returncode = proc.wait()
    return returncode, tail


def _install_container(args) -> int:
    """Pull the GNINA container image and point the wrapper at it.

    This is the route for any host whose glibc is older than the release binary's
    (RHEL/Rocky, most HPC): the image carries its own glibc, CUDA and cuDNN.
    """
    runtime = _container_runtime(args.runtime)
    if not runtime:
        print("error: neither apptainer nor singularity found on PATH. On HPC try "
              "`module load apptainer` (or singularity) first.", file=sys.stderr)
        return 1
    install_dir = (Path(args.dir).expanduser().resolve() if args.dir
                   else default_dir().resolve())
    image = install_dir / "gnina.sif"

    # Apptainer caches every downloaded layer (~10 GB for this image) and builds the SIF
    # in a temp dir. Both default to $HOME, which on HPC is a small quota — the pull then
    # dies with "disk quota exceeded" after downloading most of it. Point both at the
    # install directory, which the user already chose for its space.
    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir \
        else install_dir / ".apptainer_cache"
    tmp_dir = cache_dir.parent / ".apptainer_tmp"
    home = str(Path.home().resolve())

    def _under_home(value: str) -> bool:
        try:
            return str(Path(value).expanduser().resolve()).startswith(home + os.sep)
        except Exception:
            return False

    pull_env = dict(os.environ)
    for var, value in (("APPTAINER_CACHEDIR", cache_dir), ("SINGULARITY_CACHEDIR", cache_dir),
                       ("APPTAINER_TMPDIR", tmp_dir), ("SINGULARITY_TMPDIR", tmp_dir)):
        existing = pull_env.get(var)
        # Respect a deliberate setting, but NOT one pointing into HOME: that is the
        # default that just failed with "disk quota exceeded", and silently honouring
        # it would reproduce the failure.
        if not existing or _under_home(existing):
            pull_env[var] = str(value)
    if any(_under_home(os.environ.get(v, "")) for v in
           ("APPTAINER_CACHEDIR", "SINGULARITY_CACHEDIR")):
        print("  note: your APPTAINER_CACHEDIR pointed into HOME — overriding it so the "
              "multi-GB layers do not hit the HOME quota.")

    pull = [runtime, "pull", str(image), args.image]

    if image.is_file() and not args.force_download:
        print(f"Image already present ({_human(image.stat().st_size)}): {image}\n"
              "  (use --force-download to pull it again)")
    else:
        print("$ " + " ".join(pull))
        print(f"  cache: {pull_env['APPTAINER_CACHEDIR']}\n"
              f"  tmp:   {pull_env['APPTAINER_TMPDIR']}\n"
              "  (kept off HOME — the layers are several GB)\n"
              "  Downloading several GB; apptainer's own progress follows.")
        if not args.dry_run:
            install_dir.mkdir(parents=True, exist_ok=True)
            Path(pull_env["APPTAINER_CACHEDIR"]).mkdir(parents=True, exist_ok=True)
            Path(pull_env["APPTAINER_TMPDIR"]).mkdir(parents=True, exist_ok=True)
            image.unlink(missing_ok=True)
            returncode, tail = _run_streaming(pull, pull_env)
            if returncode != 0:
                if "quota exceeded" in tail or "no space left" in tail:
                    print(f"\nerror: ran out of space while caching layers.\n"
                          f"  The cache was {pull_env['APPTAINER_CACHEDIR']} — point it "
                          "somewhere bigger with --cache-dir, e.g.\n"
                          f"    chemflow gnina-env install --edition container "
                          f"--dir {install_dir} --cache-dir /lscratch/$SLURM_JOB_ID\n"
                          "  Also clear any half-written cache in HOME:\n"
                          "    rm -rf ~/.apptainer/cache ~/.singularity/cache",
                          file=sys.stderr)
                else:
                    print(f"\nerror: pulling {args.image} failed (exit {returncode}). "
                          "On a compute node without internet, pull it on a login or "
                          "data-transfer node first.", file=sys.stderr)
                return returncode

    wrapper = install_dir / "gnina"
    if args.dry_run:
        print(f"$ write container wrapper {wrapper} -> {runtime} exec --nv {image} gnina")
        return 0

    # The layer cache is only needed to BUILD the SIF; once that exists it is several GB
    # of dead weight on the same disk the user is trying to conserve.
    cache = Path(pull_env["APPTAINER_CACHEDIR"])
    if not args.keep_cache and cache.is_dir() and cache.name == ".apptainer_cache":
        freed = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file())
        shutil.rmtree(cache, ignore_errors=True)
        shutil.rmtree(Path(pull_env["APPTAINER_TMPDIR"]), ignore_errors=True)
        if freed:
            print(f"Removed the layer cache ({_human(freed)} reclaimed; --keep-cache to keep it)")

    write_container_wrapper(wrapper, runtime, image)
    where = write_location(install_dir, wrapper, None, edition="container")
    version = _version_text(wrapper)
    print(f"\nGNINA (container) ready\n  runtime: {runtime}\n  image:   {image}\n"
          f"  wrapper: {wrapper}\n  version: {version or '(unknown)'}\n"
          f"  recorded in {where}")
    print("\nThe container carries its own glibc, CUDA and cuDNN — the host only provides "
          "the GPU driver.\nNothing else changes: `chemflow alchemfold dock ... --engine "
          "gnina` and the desktop use this wrapper.")
    return 0


def _install(args) -> int:
    if args.edition == "container":
        return _install_container(args)
    return _install_binary(args)


def _install_binary(args) -> int:
    tool = args.tool or _conda_tool()
    if not tool and not args.no_env:
        print("error: neither mamba nor conda found on PATH. On HPC, load conda first, "
              "then retry; otherwise install Miniforge. (Use --no-env to only download "
              "the binary, without the cuDNN 9 env.)", file=sys.stderr)
        return 1
    install_dir = (Path(args.dir).expanduser().resolve() if args.dir
                   else default_dir().resolve())

    # --- 1. the conda env (cuDNN 9 + RDKit/Open Babel) ----------------------
    env_prefix: str | None = None
    if not args.no_env:
        exists = _env_exists(tool, args.env)
        commands: list[list[str]] = []
        if args.recreate and exists:
            commands.append([tool, "env", "remove", "-y", "-n", args.env])
            exists = False
        elif exists:
            print(f"Environment '{args.env}' already exists — updating it "
                  f"(use --recreate for a clean rebuild).")
        src = _repo_root() / "env" / "environment-gnina.yaml"
        if not src.is_file():
            print(f"error: {src} not found", file=sys.stderr)
            return 1
        commands += env_commands(args.env, str(src), tool=tool, exists=exists)
        for command in commands:
            print("$ " + " ".join(command))
            if args.dry_run:
                continue
            rc = subprocess.run(command, check=False).returncode
            if rc != 0:
                print(f"error: command failed (exit {rc}): {' '.join(command)}",
                      file=sys.stderr)
                return rc
        if not args.dry_run:
            env_prefix = _env_prefix(tool, args.env)

        # Link chemflow in (editable, no deps) so `chemflow ...` also runs from this env.
        if args.link_chemflow and not args.dry_run:
            link = [tool, "run", "-n", args.env, "pip", "install", "-e", str(_repo_root()),
                    "--no-deps", "--no-build-isolation"]
            print("$ " + " ".join(link))
            if subprocess.run(link, check=False).returncode != 0:
                print("warning: could not link chemflow into the env. GNINA itself is "
                      "unaffected — AlchemFold runs the binary by absolute path.",
                      file=sys.stderr)

    # --- 2. the static binary ----------------------------------------------
    binary_path = install_dir / "gnina.bin"
    if args.binary:
        source = Path(args.binary).expanduser().resolve()
        if not source.is_file():
            print(f"error: --binary {source} not found", file=sys.stderr)
            return 1
        print(f"$ cp {source} {binary_path}")
        if not args.dry_run:
            install_dir.mkdir(parents=True, exist_ok=True)
            if source != binary_path:
                shutil.copy2(source, binary_path)
    elif binary_path.is_file() and not args.force_download:
        print(f"Binary already present ({_human(binary_path.stat().st_size)}): {binary_path}\n"
              "  (use --force-download to fetch it again)")
    else:
        urls = ([args.url] if args.url else
                [_RELEASE_URL.format(version=args.version, asset=a)
                 for a in asset_candidates(args.version, args.cuda)])
        print(f"Downloading the GNINA static binary (~2 GB) to {binary_path}")
        if args.dry_run:
            for url in urls:
                print(f"$ curl -L -o {binary_path} {url}")
        else:
            install_dir.mkdir(parents=True, exist_ok=True)
            last: Exception | None = None
            for url in urls:
                print(f"  from {url}")
                try:
                    download(url, binary_path)
                    last = None
                    break
                except Exception as exc:       # try the next asset name
                    print(f"  ! {type(exc).__name__}: {exc}", file=sys.stderr)
                    last = exc
            if last is not None:
                print("error: could not download the GNINA binary. Download it by hand "
                      "from https://github.com/gnina/gnina/releases and re-run with "
                      "`--binary /path/to/gnina`.", file=sys.stderr)
                return 1
    if not args.dry_run and binary_path.is_file():
        _make_executable(binary_path)

    # --- 3. the LD_LIBRARY_PATH wrapper -------------------------------------
    prefix = str(env_prefix or "")
    wrapper = install_dir / "gnina"
    if args.dry_run:
        print(f"$ write wrapper {wrapper} -> {binary_path}")
        return 0
    write_wrapper(wrapper, binary_path, prefix)
    # Also drop the wrapper in the env's bin/, so AlchemFold's sibling-env lookup
    # (and a plain `conda activate gnina`) finds a working `gnina` on PATH.
    if env_prefix:
        try:
            write_wrapper(Path(env_prefix) / "bin" / "gnina", binary_path, prefix)
        except OSError as exc:
            print(f"warning: could not write the wrapper into {env_prefix}/bin: {exc}",
                  file=sys.stderr)

    python = _env_python(tool, args.env) if (tool and not args.no_env) else None
    where = write_location(install_dir, wrapper, python)
    print(f"\nRecorded GNINA location in {where}\n"
          f"  dir:    {install_dir}\n  binary: {wrapper}")
    if not env_prefix:
        print("\nNote: installed WITHOUT the conda env, so nothing puts cuDNN 9 on "
              "LD_LIBRARY_PATH. If gnina fails with 'libcudnn.so.9: cannot open shared "
              "object file', re-run without --no-env.")
    if str(install_dir).startswith(str(Path.home())):
        print(f"\nNote: the ~2 GB binary is under your HOME ({install_dir}). "
              "Use --dir <big disk>/gnina to keep it off that quota.")
    print("\nGNINA is ready. Check it with:\n"
          "    chemflow gnina-env status\n"
          "    chemflow gnina-env gpu-test --dock\n"
          "Then pick engine 'GNINA' on the AI docking & screening page, or run\n"
          "    chemflow alchemfold dock generate --engine gnina -o docking.yaml")
    return 0


def locate_binary(args=None) -> Path | None:
    """The gnina wrapper/binary to run: CLI flag, env var, recorded file, PATH."""
    explicit = getattr(args, "binary", None) if args else None
    for candidate in (explicit, os.environ.get("CHEMFLOW_GNINA_BINARY"),
                      read_location().get("binary")):
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser()
    recorded_dir = getattr(args, "dir", None) if args else None
    for base in (recorded_dir, os.environ.get("CHEMFLOW_GNINA_DIR"),
                 read_location().get("dir"), default_dir()):
        if base and (Path(base).expanduser() / "gnina").is_file():
            return Path(base).expanduser() / "gnina"
    found = shutil.which("gnina")
    return Path(found) if found else None


_GLIBC_ERROR = re.compile(r"version `?GLIBC_([0-9.]+)'? not found")


def glibc_too_old(text: str) -> str | None:
    """The glibc version a binary demands, when the host's loader rejected it."""
    m = _GLIBC_ERROR.search(text or "")
    return m.group(1) if m else None


def _version_text(binary: Path) -> str:
    try:
        proc = subprocess.run([str(binary), "--version"], capture_output=True,
                              text=True, timeout=120)
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        return next((ln.strip() for ln in out if "gnina" in ln.lower()), out[-1] if out else "")
    except Exception as exc:
        return f"FAILED to run: {type(exc).__name__}: {exc}"


def _status(args) -> int:
    binary = locate_binary(args)
    print(f"GNINA environment: {args.env}")
    edition = read_location().get("edition", "binary")
    print(f"  edition   {edition}")
    if not binary:
        print("  binary    NOT found — run `chemflow gnina-env install`")
        return 1
    size = binary.stat().st_size if binary.is_file() else 0
    real = binary.with_name("gnina.bin")
    sif = binary.with_name("gnina.sif")
    print(f"  wrapper   {binary}")
    if edition == "container" and sif.is_file():
        print(f"  image     {sif}  ({_human(sif.stat().st_size)})")
    elif real.is_file():
        print(f"  binary    {real}  ({_human(real.stat().st_size)})")
    elif size:
        print(f"  binary    {binary}  ({_human(size)})")
    version = _version_text(binary)
    print(f"  version   {version or '(no output)'}")
    need = glibc_too_old(version)
    lib = missing_library(version)
    if need:
        print(f"  -> this host's glibc is older than the {need} the release binary was "
              "built against.\n"
              "     glibc is forward-compatible only, so the loader rejects the binary "
              "before it starts;\n"
              "     LD_LIBRARY_PATH and conda packages CANNOT fix this. Use the "
              "container instead:\n"
              f"       chemflow gnina-env install --edition container --dir "
              f"{Path(binary).parent}\n"
              "     (the image brings its own glibc, CUDA and cuDNN; the host only "
              "provides the GPU driver)")
    elif lib:
        print(f"  -> the binary cannot start: {lib} is missing.\n"
              f"     That library belongs in the '{args.env}' env, and the wrapper puts "
              "that env's lib/ on LD_LIBRARY_PATH. Re-run `chemflow gnina-env install` "
              "to update the env (the ~2 GB binary is NOT re-downloaded), or install it "
              f"directly:\n"
              f"       mamba install -n {args.env} -c conda-forge "
              + ("cuda-cudart cuda-libraries 'cuda-version=12.*'"
                 if "cudart" in lib or "cublas" in lib or "cufft" in lib
                 or "curand" in lib or "cusolver" in lib or "cusparse" in lib
                 or "nvrtc" in lib
                 else ("'cudnn>=9,<10'" if "cudnn" in lib else f"<package providing {lib}>"))
              + "\n")
    elif "FAILED" in version:
        print("  -> the binary did not run. Re-run `chemflow gnina-env install`, or "
              "check the path.")

    # The conda env only backs the "binary" edition (it supplies CUDA/cuDNN). A container
    # install carries its own runtime, so probing the env there would report a missing
    # env as a problem when it is simply not part of that setup.
    tool = args.tool or _conda_tool()
    if edition == "container":
        print("  env       not used by the container edition")
    elif tool:
        probe = ("import importlib\n"
                 "for m in ('rdkit','openbabel','numpy','chemflow'):\n"
                 "    try:\n"
                 "        mod=importlib.import_module(m)\n"
                 "        print(' ', m, getattr(mod,'__version__','ok'))\n"
                 "    except Exception as e:\n"
                 "        print(' ', m, 'MISSING', type(e).__name__)\n")
        proc = subprocess.run([tool, "run", "-n", args.env, "python", "-c", probe],
                              capture_output=True, text=True)
        if proc.returncode == 0:
            print("  env packages:")
            print(proc.stdout.rstrip())
        else:
            print(f"  env '{args.env}' not usable (prep tools unavailable)")
    smi = shutil.which("nvidia-smi")
    if smi:
        proc = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True)
        for line in (proc.stdout or "").strip().splitlines():
            print(f"  GPU       {line.strip()}")
    else:
        print("  GPU       nvidia-smi not found (CPU-only host — use cnn_scoring: none "
              "or gnina_no_gpu: true)")
    return 0


def _gpu_test(args) -> int:
    binary = locate_binary(args)
    if not binary:
        print("error: GNINA not installed — run `chemflow gnina-env install` first.",
              file=sys.stderr)
        return 1
    results: list[tuple[str, bool]] = []
    version = _version_text(binary)
    print(f"gnina --version -> {version}")
    results.append(("binary runs", "FAILED" not in version and bool(version)))

    smi = shutil.which("nvidia-smi")
    gpu_ok = False
    if smi:
        gpu_ok = subprocess.run([smi], capture_output=True).returncode == 0
    print(f"GPU visible: {'yes' if gpu_ok else 'no (GNINA will run on CPU)'}")
    results.append(("GPU visible", gpu_ok))

    if args.dock:
        import time

        workdir = (Path(args.workdir).expanduser() / args.jobname).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        receptor, ligand = _tiny_example(workdir)
        out = workdir / "docked.sdf"
        command = [str(binary), "-r", str(receptor), "-l", str(ligand),
                   "--autobox_ligand", str(ligand), "--autobox_add", "4",
                   "-o", str(out), "--seed", "0", "--exhaustiveness", "4",
                   "--num_modes", "3", "--cpu", "2"]
        print("$ " + " ".join(command))
        t0 = time.time()
        rc = subprocess.run(command, check=False).returncode
        took = time.time() - t0
        ok = rc == 0 and out.is_file() and out.stat().st_size > 0
        print(f"tiny docking finished in {took:.1f}s -> {out} ({'ok' if ok else 'FAILED'})")
        results.append(("tiny docking example", ok))

    print("\n== Summary ==")
    for name, passed in results:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    all_ok = all(p for _, p in results)
    print("GNINA TEST: " + ("PASSED" if all_ok else "FAILED"))
    return 0 if all_ok else 1


_TINY_RECEPTOR = """\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N
ATOM      2  CA  ALA A   1      11.458  10.000  10.000  1.00  0.00           C
ATOM      3  C   ALA A   1      12.009  11.420  10.000  1.00  0.00           C
ATOM      4  O   ALA A   1      11.257  12.390  10.000  1.00  0.00           O
ATOM      5  CB  ALA A   1      11.982   9.240  11.212  1.00  0.00           C
ATOM      6  N   GLY A   2      13.340  11.540  10.000  1.00  0.00           N
ATOM      7  CA  GLY A   2      14.000  12.840  10.000  1.00  0.00           C
ATOM      8  C   GLY A   2      15.510  12.690  10.000  1.00  0.00           C
ATOM      9  O   GLY A   2      16.040  11.580  10.000  1.00  0.00           O
END
"""

_TINY_LIGAND = """\
ethanol
     RDKit          3D

  3  2  0  0  0  0  0  0  0  0999 V2000
   13.0000   11.0000   12.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   14.5000   11.0000   12.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   15.0000   12.3000   12.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
$$$$
"""


def _tiny_example(workdir: Path) -> tuple[Path, Path]:
    """A 2-residue receptor and a 3-heavy-atom ligand — just enough to exercise the binary."""
    receptor = workdir / "tiny_receptor.pdb"
    ligand = workdir / "tiny_ligand.sdf"
    receptor.write_text(_TINY_RECEPTOR, encoding="utf-8")
    ligand.write_text(_TINY_LIGAND, encoding="utf-8")
    return receptor, ligand


def add_gnina_env_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "gnina-env",
        help="Install GNINA (CNN docking) — conda env with cuDNN 9 + the static binary")
    commands = parser.add_subparsers(dest="gnina_env_command", required=True)

    install = commands.add_parser(
        "install", help="Create the env (cuDNN 9, RDKit, Open Babel) and download the binary")
    install.add_argument("--edition", choices=["binary", "container"], default="binary",
                         help="binary: conda env + the upstream release binary (needs a "
                              "host glibc at least as new as the build's, i.e. Ubuntu "
                              "22.04+). container: pull the GNINA image and run it with "
                              "apptainer/singularity — the right choice on RHEL/Rocky "
                              "and most HPC, where the binary fails with "
                              "'GLIBC_2.35 not found'")
    install.add_argument("--image", default="docker://gnina/gnina:latest",
                         help="container image to pull (--edition container)")
    install.add_argument("--runtime", default=None,
                         help="apptainer | singularity (default: whichever is on PATH)")
    install.add_argument("--cache-dir", default=None,
                         help="where apptainer caches image layers while pulling "
                              "(default: <dir>/.apptainer_cache). The layers are several "
                              "GB, so NOT $HOME on a quota'd cluster; /lscratch/$SLURM_JOB_ID "
                              "is a good choice inside a job")
    install.add_argument("--keep-cache", action="store_true",
                         help="keep the layer cache after a successful pull "
                              "(default: delete it to reclaim the space)")
    install.add_argument("--env", default=_DEFAULT_ENV,
                         help=f"conda env name (default {_DEFAULT_ENV})")
    install.add_argument("--dir", default=None,
                         help="where to put the ~2 GB binary (default: $CHEMFLOW_GNINA_DIR, "
                              "else <ChemFlow root>/gnina, next to src/)")
    install.add_argument("--version", default=_DEFAULT_VERSION,
                         help=f"GNINA release to download (default {_DEFAULT_VERSION})")
    install.add_argument("--cuda", default=_DEFAULT_CUDA,
                         help=f"CUDA build of the release asset, e.g. 12.8 (default "
                              f"{_DEFAULT_CUDA}); the plain 'gnina' asset is tried as a fallback")
    install.add_argument("--url", default=None,
                         help="download the binary from this exact URL instead (air-gapped "
                              "mirrors, a self-hosted build)")
    install.add_argument("--binary", default=None,
                         help="use a binary already on disk instead of downloading")
    install.add_argument("--force-download", action="store_true",
                         help="re-download even if the binary is already there")
    install.add_argument("--no-env", action="store_true",
                         help="only install the binary, skip the conda env (then nothing "
                              "provides cuDNN 9 — see the note in env/environment-gnina.yaml)")
    install.add_argument("--recreate", action="store_true",
                         help="remove the env first and rebuild")
    install.add_argument("--link-chemflow", action=argparse.BooleanOptionalAction, default=True,
                         help="pip install -e chemflow into the env (--no-deps; default: on)")
    install.add_argument("--tool", default=None, help="mamba | conda (default: mamba if present)")
    install.add_argument("--dry-run", action="store_true", help="print the steps only")
    install.set_defaults(func=_install)

    status = commands.add_parser("status", help="Show the binary, its version, cuDNN and GPU")
    status.add_argument("--env", default=_DEFAULT_ENV)
    status.add_argument("--dir", default=None)
    status.add_argument("--binary", default=None)
    status.add_argument("--tool", default=None)
    status.set_defaults(func=_status)

    gtest = commands.add_parser(
        "gpu-test", help="Check the binary runs and the GPU is visible; --dock runs a tiny docking")
    gtest.add_argument("--env", default=_DEFAULT_ENV)
    gtest.add_argument("--dir", default=None)
    gtest.add_argument("--binary", default=None)
    gtest.add_argument("--dock", action="store_true",
                       help="also dock a tiny built-in example (a few seconds)")
    gtest.add_argument("--jobname", default="gnina_gpu_test",
                       help="job folder name: everything is written to <workdir>/<jobname>/")
    gtest.add_argument("--workdir", default=".",
                       help="base folder for the job folder (default: current dir)")
    gtest.set_defaults(func=_gpu_test)
