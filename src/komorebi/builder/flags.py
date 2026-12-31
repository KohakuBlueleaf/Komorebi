"""Out-of-tree builds against a configured tt-metal tree.

Host and Python-module builds take their flags from tt-metal's own targets (the X280
runtime's, else tt_metal's library and an example); images use the X280 runtime's files.
"""

import functools
import shlex
import subprocess
from pathlib import Path

from komorebi import _env


class BuildError(RuntimeError):
    """A build could not be set up or a build step failed."""


# tt-metal's own build.ninja statements: the X280 runtime's library (compile flags, with
# tt_metal's), its priming test (link libraries), ttnn's nanobind library and archive.
X280_LIBRARY = "build tt_metal/fabric/experimental/x280/CMakeFiles/x280_device.dir/"
X280_LINK = "build test/tt_metal/x280/x280_prime_test:"
NANOBIND = (
    "build ttnn/CMakeFiles/nanobind-static-abi3.dir/",
    "ttnn/libnanobind-static-abi3.a",
)
# A tree without the X280 runtime: tt_metal's own implementation library (compile flags)
# and the first programming example (link libraries), statements every build has.
TT_METAL_LIBRARY = "build tt_metal/impl/CMakeFiles/impl.dir/"
TT_METAL_LINK = "build programming_examples/metal_example_add_2_integers_in_riscv:"
# The option that adds the X280 runtime; tt-metal accepts it only with its tests on.
X280_OPTION = "-DTT_METAL_BUILD_X280=ON (with -DTT_METAL_BUILD_TESTS=ON)"
# The warning tt_metal/CMakeLists.txt adds for tt-metal's own sources: not carried over.
_OWN_WARNINGS = {"-Wunused-parameter"}

# Each kind: compile flags after the tree's, link flags, whether it links nanobind.
TEMPLATES = {
    "host": ([], ["-O3", "-rdynamic"], False),
    "pymodule": (
        ["-Os", "-ffunction-sections", "-fdata-sections"],
        ["-O3", "-shared", "-Wl,--gc-sections", "-rdynamic"],
        True,
    ),
}

_X280_TARGET = ["-mcpu=sifive-x280", "-march=rv64gc", "-mabi=lp64d"]


def ninja_block(build_directory, header_prefix, missing=None):
    """The variables of the first build.ninja statement starting with header_prefix;
    `missing` is the error when there is none."""
    text = ninja_text(build_directory)
    at = text.find(f"\n{header_prefix}")
    if at < 0:
        said = f"no build statement starting with {header_prefix!r}"
        raise BuildError(missing or said)
    block, end = {}, text.find("\n", at + 1)
    while end >= 0 and text.startswith("  ", end + 1):
        start, end = end + 1, text.find("\n", end + 1)
        key, _, value = text[start : end if end >= 0 else None].partition("=")
        block[key.strip()] = value.strip()
    return block


def ninja_text(build_directory):
    """build.ninja's text after a newline (a statement starts after one), read once
    while its size and time stay: tt-metal's is 8 MB, asked several times a start."""
    path = Path(build_directory) / "build.ninja"
    if not path.is_file():
        raise BuildError(f"{path} not found: the tree is not built")
    found = path.stat()
    return _text(path, found.st_size, found.st_mtime_ns, found.st_ctime_ns)


@functools.lru_cache(maxsize=1)
def _text(path, *stamp):
    return "\n" + path.read_text()


def required(block, name, header_prefix):
    """The variable `name` of a build statement; a BuildError names the statement."""
    if name not in block:
        raise BuildError(f"build statement {header_prefix!r} has no {name}")
    return block[name]


def nanobind_flags(tree):
    """nanobind's include directories, as system ones (as ttnn/CMakeLists.txt gives
    them to its users), and its archive."""
    build_directory = Path(tree) / "build"
    missing = f"{tree} has no nanobind library: the tree is configured without ttnn"
    block = ninja_block(build_directory, NANOBIND[0], missing)
    includes = []
    for token in shlex.split(block.get("INCLUDES", "")):
        if token.startswith("-I"):
            includes += ["-isystem", token[2:]]
    return includes, [str(build_directory / NANOBIND[1])]


def has_x280(tree):
    """True when `tree`'s build has the X280 runtime's library (its build.ninja names
    it); the host module is then built with the X280 dispatcher."""
    return f"\n{X280_LIBRARY}" in ninja_text(Path(tree) / "build")


def without_pch(flags):
    """A statement's compile flags less its precompiled header's: tt_metal's library is
    built with one of its own, which an outside source does not have."""
    kept, skip = [], 0
    for i, flag in enumerate(flags):
        if skip:
            skip -= 1
        elif flag == "-Xclang" and flags[i + 1 : i + 2] in (
            ["-include-pch"],
            ["-include"],
        ):
            skip = 3  # -include-pch (or -include), -Xclang, the file
        elif flag not in ("-Winvalid-pch", "-Werror"):
            kept.append(flag)
    return kept


def cxx_commands(kind, tree, out, source, includes=(), defines=()):
    """The compile and link commands of one C++ host or Python module, as lists. With
    the X280 runtime the flags are its library's and its priming test's, and
    KM_HOST_X280 is 1; without it, tt_metal's library's (less its precompiled header and
    -Werror) and a programming example's (TT_METAL_LIBRARY, TT_METAL_LINK)."""
    build_directory = Path(tree) / "build"
    compile_flags, link_flags, nanobind = TEMPLATES[kind]
    x280 = has_x280(tree)
    compile_header = X280_LIBRARY if x280 else TT_METAL_LIBRARY
    link_header = X280_LINK if x280 else TT_METAL_LINK
    compile_vars = ninja_block(build_directory, compile_header)
    link_vars = ninja_block(build_directory, link_header)
    system, archives = nanobind_flags(tree) if nanobind else ([], [])
    tree_flags = shlex.split(required(compile_vars, "FLAGS", compile_header))
    if not x280:
        tree_flags = without_pch(tree_flags)
    out = Path(out)
    object_file = out.with_suffix(".o")
    compile_command = (
        ["clang++-20"]
        + shlex.split(compile_vars.get("DEFINES", ""))
        # Where the tree's X280 images are, as tt-metal gives its own X280 tests.
        + [f'-DX280_IMAGE_DIR="{_env.x280_image_directory(tree)}"']
        + [f"-DKM_HOST_X280={int(x280)}"]
        + [f"-D{define}" for define in defines]
        + [f"-I{include_path}" for include_path in includes]
        + shlex.split(compile_vars.get("INCLUDES", ""))
        + system
        + [flag for flag in tree_flags if flag not in _OWN_WARNINGS]
        + compile_flags
        + ["-c", str(source), "-o", str(object_file)]
    )

    # Library names in the link statement are relative to the build directory.
    libraries = [
        str(build_directory / token) if not token.startswith(("-", "/")) else token
        for token in shlex.split(required(link_vars, "LINK_LIBRARIES", link_header))
    ]
    link_command = [
        "clang++-20",
        *link_flags,
        str(object_file),
        "-o",
        str(out),
        *archives,
        *libraries,
    ]
    return compile_command, link_command


def image_commands(tree, out, sources, includes=(), defines=(), listed=False):
    """The commands that build one X280 image: compile each source, link, objcopy.

    `includes` and `defines` go to every compile, ahead of the runtime's include
    directory. `listed`: each compile lists the files it read in a .d beside its object.
    """
    gcc = _env.sfpi_bin(tree) / "riscv-tt-elf-gcc"
    objcopy = _env.sfpi_bin(tree) / "riscv-tt-elf-objcopy"
    include = _env.x280_source_directory(tree) / "include"
    cflags = _X280_TARGET + [
        "-nostdlib", "-nostartfiles", "-ffreestanding", "-O2", "-g", "-Wall",
        "-Werror", "-mcmodel=medany",
    ]  # fmt: skip
    cflags += [f"-D{define}" for define in defines] + [
        f"-I{include_path}" for include_path in includes
    ]
    cflags.append(f"-I{include}")
    cflags += ["-MD"] if listed else []
    out = Path(out)
    commands, objects = [], []
    for source in sources:
        object_file = out.parent / (Path(source).stem + ".x280.o")
        commands.append([str(gcc), *cflags, "-c", str(source), "-o", str(object_file)])
        objects.append(str(object_file))
    elf = out.with_suffix(".elf")
    commands.append(
        [
            str(gcc),
            *_X280_TARGET,
            "-nostdlib",
            "-Wl,--defsym=X280_REQUIRE_NO_BSS=1",
            "-Wl,--no-warn-rwx-segments",
            "-T",
            str(_env.x280_linker_script(tree)),
            "-o",
            str(elf),
            *map(str, _env.x280_objects(tree)),
            *objects,
        ]
    )
    commands.append([str(objcopy), "-O", "binary", str(elf), str(out)])
    return commands


def run(commands):
    """Runs each command in order; a failing one raises BuildError."""
    for command in commands:
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise BuildError(f"{shlex.join(command)}: {error}") from error


def build_cxx(kind, tree, out, source, includes=(), defines=()):
    """Compiles and links one C++ host ("host") or nanobind module ("pymodule")."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    run(cxx_commands(kind, tree, out, source, includes, defines))


def build_image(tree, out, sources, includes=(), defines=(), listed=False):
    """Compiles and links one X280 image into `out` (a .bin; the .elf is beside it, and
    with `listed` image_commands' lists)."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    run(image_commands(tree, out, sources, includes, defines, listed))
