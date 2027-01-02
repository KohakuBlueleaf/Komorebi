"""The dispatcher image and the native host module: found prebuilt beside the
package, else built once against the tt-metal tree into a cache directory.

    python -m komorebi.device.native [--tree TREE]  # build both now, print their paths
"""

import argparse
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

from komorebi import _env
from komorebi.builder import flags as build
from komorebi.errors import KomorebiError, NoDispatcher

IMAGE = "km-dispatch.bin"
MODULE = "_km_host"
MODULE_FILE = f"{MODULE}.abi3.so"
RUNTIME_FILE = f"{MODULE}.runtime"  # beside a prebuilt module: the runtime it is for
CACHE_VARIABLE = "KMR_CACHE"
PLACEHOLDER = Path("/OUT")  # the output directory in the commands that are hashed
# the load's wait for Tracy's listener (tt-metal issue 64717, _wait_for_listener)
LISTEN_WAIT_S = 2.0
LISTEN_POLL_S = 0.001
LISTEN_WAITED = {}  # {"seconds": the load's wait, "listening": it appeared}: a probe's


def native_directory():
    """The native layer's source directory beside the package in a checkout, or None."""
    path = _env.package_directory().parent / "komorebi_native"
    return path if path.is_dir() else None


def kernel_directory():
    """The dispatcher's sources (and its host interface, km_dispatch.h)."""
    return _require_native() / "x280" / "kernel"


def module_source():
    """The native host module's source."""
    return _require_native() / "csrc" / "host" / "km_host.cpp"


def engines_directory():
    """The engines' plain-C sources, compiled into the dispatcher image."""
    return _require_native() / "x280" / "engines"


def kmx_directory():
    """The kmx library: start-up, kmx.h and the layout it shares with the host."""
    return _require_native() / "x280" / "kmx"


def includes():
    """The include directories of the image and the module: the ABI, the kernel, the
    engines."""
    return [_require_native() / "include", kernel_directory(), engines_directory()]


def cache_directory(environ=None):
    """KMR_CACHE if set, else build/komorebi in a checkout, else ~/.cache/komorebi."""
    value = (os.environ if environ is None else environ).get(CACHE_VARIABLE)
    if value:
        return Path(value).expanduser()
    checkout = _env.package_directory().parents[1]
    if (checkout / "pyproject.toml").is_file():
        return checkout / "build" / "komorebi"
    return Path.home() / ".cache" / "komorebi"


def source_key(paths, tree):
    """A short hash of the files under `paths` (sorted) and of the tree's path."""
    digest = hashlib.sha256(str(Path(tree).resolve()).encode())
    files = []
    for path in map(Path, paths):
        files += sorted(path.rglob("*")) if path.is_dir() else [path]
    for path in files:
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def inputs_key(commands, sources):
    """A short hash of a build's inputs: its commands (compilers, flags, libraries),
    the size and time of every file they name, and the sources' contents."""
    digest = hashlib.sha256()
    for command in commands:
        for arg in command:
            digest.update(arg.encode() + b"\0")
            named = shutil.which(arg) if "/" not in arg else arg
            if named and Path(named).is_file():
                info = Path(named).stat()
                digest.update(f"{info.st_size}:{info.st_mtime_ns}".encode())
    digest.update(source_key(sources, "/").encode())
    return digest.hexdigest()[:16]


@contextlib.contextmanager
def scratch(name):
    """A temporary directory in the cache, on the disk of what is moved out of it."""
    cache_directory().mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=cache_directory()))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build_whole(out, make):
    """Builds `out` with make(path) into a temporary directory beside it, then moves
    it into place: an interrupted or concurrent build never leaves a partial file."""
    with scratch(out.parent.name) as work:
        make(work / out.name)
        out.parent.mkdir(exist_ok=True)
        os.replace(work / out.name, out)


def _require_native():
    found = native_directory()
    if found is None:
        raise build.BuildError("the native sources are not beside the package")
    return found


def _tree(tree):
    source = None
    if tree is None:
        tree, source = _env.find_tree()
    if tree is None:
        raise build.BuildError(
            f"set {_env.HOME_VARIABLE} to a built tt-metal tree, or install "
            f"{_env.RUNTIME_SOURCE} (pip install 'komorebi-tt[runtime]')"
        )
    if source == _env.RUNTIME_SOURCE:
        _refuse_other_runtime()  # before "kmr setup", which would fetch for it
    if source == _env.RUNTIME_SOURCE and _env.x280_compiler(tree) is None:
        raise build.BuildError(
            f"{tree} has no RISC-V compiler yet: run `kmr setup` once (it fetches the "
            "compiler, then prepares the card), or `kmr sfpi` for the compiler alone"
        )
    return Path(tree)


def metal_tree(tree=None):
    """`tree`, else TT_METAL_HOME's tree, else the runtime package's root (a
    BuildError if none)."""
    return _tree(tree)


def image_path(tree=None, defines=()):
    """The dispatcher image: prebuilt beside the package, else built in the cache.

    `defines` or a given `tree` always builds (the prebuilt image is the default
    tree's, and no variant is shipped prebuilt).
    """
    prebuilt = _env.package_directory() / IMAGE
    if prebuilt.is_file() and not defines and tree is None:
        return prebuilt
    tree = _tree(tree)
    sources = [kernel_directory() / "main.c", engines_directory() / "km_graph_engine.c"]
    defines = list(defines)
    commands = build.image_commands(
        tree, PLACEHOLDER / IMAGE, sources, includes(), defines
    )
    out = cache_directory() / f"image-{inputs_key(commands, includes())}" / IMAGE
    if not out.is_file():
        build_whole(
            out,
            lambda path: build.build_image(
                tree, path, sources, includes=includes(), defines=defines
            ),
        )
    return out


def compiled_from(work):
    """Every file that the compiles in `work` read, as the compiler's -MD lists them."""
    found = set()
    for listed in work.glob("*.d"):
        text = listed.read_text().replace("\\\n", " ").partition(":")[2]
        names = re.split(r"(?<!\\)\s+", text.strip())
        found |= {re.sub(r"\\([ #])", r"\1", name) for name in names if name}
    return sorted({str(Path(name).resolve()) for name in found})


def image_of(key, files):
    """Where a thread's image lies: named by its build's key and what `files` hold."""
    digest = hashlib.sha256(key.encode())
    for path in files:
        digest.update(f"{path} {_env.file_digest(path)}\n".encode())
    return cache_directory() / f"thread-{digest.hexdigest()[:16]}" / "thread.bin"


def thread_image(thread, tree=None, programs=(), check=None):
    """The image of a program's X280 thread (program.thread.Thread), linked with kmx,
    built once into the cache for the files its build read; `programs`: the run's when
    it has several (their numbers and handlers defined for the C). `check`: called
    before a build only; false: nothing is built, None."""
    tree = _tree(tree)
    sources = [*thread.source_paths(), kmx_directory() / "kmx.c"]
    extra = [Path(i) for i in thread.includes]
    named = thread.all_defines(programs)
    defines = [f"{name}={value}" for name, value in sorted(named.items())]
    commands = build.image_commands(
        tree,
        PLACEHOLDER / "thread.bin",
        sources,
        [kmx_directory(), *includes(), *extra],
        defines,
    )
    key = inputs_key(commands, sources)
    # the files its last build read, with which another of the same commands is found
    read = cache_directory() / "thread-files" / f"{key}.json"
    if read.is_file():
        files = json.loads(read.read_text())
        if all(Path(path).is_file() for path in files):
            out = image_of(key, files)
            if out.is_file():
                return out
    if check is not None and not check():
        return None
    with scratch("thread") as work:
        build.build_image(
            tree,
            work / "thread.bin",
            sources,
            includes=[kmx_directory(), *includes(), *extra],
            defines=defines,
            listed=True,
        )
        files = compiled_from(work)
        out = image_of(key, files)
        for folder in (out.parent, read.parent):
            folder.mkdir(exist_ok=True)
        (work / read.name).write_text(json.dumps(files))
        os.replace(work / "thread.bin", out)
        os.replace(work / read.name, read)
    return out


def prebuilt_module():
    """The module beside the package, for the runtime package; a BuildError where there
    is none, or where it is for another runtime than the one installed."""
    prebuilt = _env.package_directory() / MODULE_FILE
    other = f"or set {_env.HOME_VARIABLE} to a built tt-metal tree"
    if not prebuilt.is_file():
        raise build.BuildError(
            "this komorebi-tt is installed from its sources, without the host module "
            f"that runs on {_env.RUNTIME_SOURCE}: install its wheel, {other}"
        )
    _refuse_other_runtime()
    return prebuilt


def _refuse_other_runtime():
    """A BuildError where the packaged module names a runtime that is not the one
    installed. Nothing where there is no module (a clone, a wheel of sources alone)."""
    named = _env.package_directory() / RUNTIME_FILE
    if not named.is_file():
        return
    wanted, there = named.read_text().strip(), _env.runtime_version()
    if there != wanted:
        raise build.BuildError(
            f"this komorebi-tt runs on {_env.RUNTIME_SOURCE} {wanted}, and {there} is "
            f"installed: pip install {_env.RUNTIME_SOURCE}=={wanted}, or set "
            f"{_env.HOME_VARIABLE} to a built tt-metal tree"
        )


def module_path(tree=None):
    """The native host module: prebuilt beside the package when the tree is the
    runtime package's (it links that runtime), else built in the cache."""
    if tree is None and _env.find_tree()[1] == _env.RUNTIME_SOURCE:
        return prebuilt_module()
    tree = _tree(tree)
    paths = [str(include) for include in includes()]
    commands = build.cxx_commands(
        "pymodule", tree, PLACEHOLDER / MODULE_FILE, module_source(), paths
    )
    key = inputs_key(commands, [*includes(), module_source()])
    out = cache_directory() / f"module-{key}" / MODULE_FILE
    if not out.is_file():
        print(
            "komorebi: building the native host module, once for these sources "
            f"(about half a minute): {out}",
            file=sys.stderr,
            flush=True,
        )
        started = time.monotonic()
        build_whole(
            out,
            lambda path: build.build_cxx(
                "pymodule", tree, path, module_source(), includes=paths
            ),
        )
        seconds = time.monotonic() - started
        print(
            f"komorebi: the native host module built ({seconds:.0f} s)",
            file=sys.stderr,
            flush=True,
        )
    return out


_LOADED_TREE = {}  # {MODULE: the tree the loaded native module was built for}


def tracy_mapped():
    """True when the runtime's Tracy library is mapped in this process."""
    with open("/proc/self/maps") as maps:
        return any("libtracy" in line for line in maps)


def listening_sockets():
    """The listening TCP sockets of this process ("socket:[inode]" of each)."""
    found = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
            if not target.startswith("socket:"):
                continue
            with socket.fromfd(int(fd), socket.AF_INET, socket.SOCK_STREAM) as copy:
                options = (socket.SO_DOMAIN, socket.SO_TYPE, socket.SO_ACCEPTCONN)
                domain, kind, accepts = (
                    copy.getsockopt(socket.SOL_SOCKET, option) for option in options
                )
        except OSError:  # closed meanwhile, or not a socket after all
            continue
        tcp = domain in (socket.AF_INET, socket.AF_INET6) and kind == socket.SOCK_STREAM
        if tcp and accepts:
            found.add(target)
    return found


def _wait_for_listener(before, mapped_before):
    """tt-metal issue 64717: Tracy's listener thread getenv()s before it binds, and an
    add to the environment meanwhile (MPI's open) frees the array it reads. When the
    load mapped Tracy: waits, writing nothing, for a listening socket not in `before`
    (its reads done), every LISTEN_POLL_S, at most LISTEN_WAIT_S."""
    if mapped_before or not tracy_mapped():
        LISTEN_WAITED.update(seconds=0.0, listening=None)
        return
    started = time.monotonic()
    while not listening_sockets() - before:
        if time.monotonic() - started > LISTEN_WAIT_S:
            LISTEN_WAITED.update(seconds=time.monotonic() - started, listening=False)
            print(
                f"komorebi: Tracy did not listen within {LISTEN_WAIT_S:g} s (every "
                "port it tries is taken?): the open goes on (tt-metal issue 64717)",
                file=sys.stderr,
                flush=True,
            )
            return
        time.sleep(LISTEN_POLL_S)
    LISTEN_WAITED.update(seconds=time.monotonic() - started, listening=True)


def require_dispatcher(module, what):
    """Raises NoDispatcher, naming `what` needed it, when the loaded native module was
    built without the X280 dispatcher (its tree has no X280 runtime)."""
    if not module.X280:
        raise NoDispatcher(
            f"{what}: this build has no X280 dispatcher (its tt-metal tree has no X280 "
            "runtime); what runs on it is the feeder harness (komorebi.tools.feeder)"
        )


def load_module(tree=None):
    """Imports the native host module (building it first if needed); a later call
    naming another tree than the loaded module's raises KomorebiError."""
    if MODULE in sys.modules:
        loaded = _LOADED_TREE.get(MODULE)
        if tree is not None and loaded not in (None, _tree(tree).resolve()):
            raise KomorebiError(
                f"the native module is loaded for {loaded}; it cannot load for {tree}"
            )
        return sys.modules[MODULE]
    path = module_path(tree)
    loader = importlib.machinery.ExtensionFileLoader(MODULE, str(path))
    spec = importlib.util.spec_from_file_location(MODULE, path, loader=loader)
    before, mapped_before = listening_sockets(), tracy_mapped()
    module = importlib.util.module_from_spec(spec)  # the dlopen: its libraries load
    loader.exec_module(module)
    _wait_for_listener(before, mapped_before)  # before anything adds to the environment
    module.set_idle_image(str(_env.x280_idle_image(_tree(tree))))
    _LOADED_TREE[MODULE] = _tree(tree).resolve()
    sys.modules[MODULE] = module
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tree", type=Path, help="tt-metal tree (default: env)")
    args = parser.parse_args(argv)
    try:
        print(image_path(args.tree))
        print(module_path(args.tree))
    except build.BuildError as error:
        print(f"komorebi.device.native: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
