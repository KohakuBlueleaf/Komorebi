"""komorebi.device.native: where the dispatcher image and the native module come
from."""

import pytest
from fake_tree import make_tree

from komorebi import _env
from komorebi.builder import flags as build
from komorebi.device import native


def test_cache_dir_and_source_key(tmp_path, monkeypatch):
    monkeypatch.setenv(native.CACHE_VARIABLE, str(tmp_path / "c"))
    assert native.cache_directory() == tmp_path / "c"
    monkeypatch.delenv(native.CACHE_VARIABLE)
    assert native.cache_directory().parts[-2:] == ("build", "komorebi")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.h").write_text("1")
    key = native.source_key([tmp_path / "a"], tmp_path)
    assert key == native.source_key([tmp_path / "a"], tmp_path)
    (tmp_path / "a" / "x.h").write_text("2")
    assert key != native.source_key([tmp_path / "a"], tmp_path)


def test_image_and_module_are_built_once_into_the_cache(tmp_path, monkeypatch):
    tree = make_tree(tmp_path / "tree")
    monkeypatch.setenv(native.CACHE_VARIABLE, str(tmp_path / "cache"))
    built = []

    def fake_image(tree_, out, sources, includes=(), defines=()):
        built.append(("image", sources, list(includes), list(defines)))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")

    def fake_cxx(kind, tree_, out, source, includes=(), defines=()):
        built.append((kind, source))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")

    monkeypatch.setattr(build, "build_image", fake_image)
    monkeypatch.setattr(build, "build_cxx", fake_cxx)
    image = native.image_path(tree)
    assert (
        image == native.image_path(tree) and image.parent.parent == tmp_path / "cache"
    )
    engine = native.engines_directory() / "km_graph_engine.c"
    assert built[0][1] == [native.kernel_directory() / "main.c", engine]
    module = native.module_path(tree)
    assert module.name == native.MODULE_FILE and module == native.module_path(tree)
    assert [entry[0] for entry in built] == ["image", "pymodule"]
    variant = native.image_path(tree, defines=["X=1"])
    assert variant != image and built[-1][3] == ["X=1"]


def test_without_a_tree_the_build_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv(native.CACHE_VARIABLE, str(tmp_path / "cache"))
    monkeypatch.delenv("TT_METAL_HOME", raising=False)
    monkeypatch.setattr(_env, "package_directory", lambda: tmp_path / "pkg")
    with pytest.raises(build.BuildError, match="TT_METAL_HOME"):
        native.module_path()


def test_the_prebuilt_module_serves_only_its_runtime_package(tmp_path, monkeypatch):
    monkeypatch.setattr(_env, "package_directory", lambda: tmp_path)
    source, there = [_env.RUNTIME_SOURCE], ["0.81.1.4"]
    monkeypatch.setattr(_env, "find_tree", lambda: (tmp_path / "rt", source[0]))
    monkeypatch.setattr(_env, "runtime_version", lambda: there[0])
    with pytest.raises(build.BuildError, match="installed from its sources"):
        native.module_path()
    (tmp_path / native.MODULE_FILE).write_bytes(b"x")
    (tmp_path / native.RUNTIME_FILE).write_text("0.81.1.4\n")
    assert native.module_path() == tmp_path / native.MODULE_FILE
    there[0] = "0.81.1.5"
    with pytest.raises(build.BuildError, match="0.81.1.4, and 0.81.1.5 is installed"):
        native.module_path()
    source[0] = _env.HOME_VARIABLE  # a tree of one's own builds its own module
    with pytest.raises(build.BuildError, match="native sources"):
        native.module_path()


def test_a_runtime_package_without_its_compiler_says_what_to_run(tmp_path, monkeypatch):
    found = tmp_path / "rt", _env.RUNTIME_SOURCE
    monkeypatch.setattr(_env, "find_tree", lambda: found)
    with pytest.raises(build.BuildError, match="kmr setup"):
        native.metal_tree()
    compiler = _env.sfpi_bin(found[0]) / "riscv-tt-elf-gcc"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("")
    assert native.metal_tree() == found[0]


def test_the_key_follows_the_build_inputs(tmp_path, monkeypatch):
    tree = make_tree(tmp_path / "tree")
    monkeypatch.setenv(native.CACHE_VARIABLE, str(tmp_path / "cache"))
    monkeypatch.setattr(
        build,
        "build_cxx",
        lambda kind, build_tree, out, *arguments, **keywords: out.write_bytes(b"x"),
    )
    first = native.module_path(tree)
    ninja = tree / "build" / "build.ninja"
    ninja.write_text(ninja.read_text().replace("-O2", "-O3"))  # another flag
    second = native.module_path(tree)
    assert first != second and first.is_file() and second.is_file()
    compiler = _env.sfpi_bin(tree) / "riscv-tt-elf-gcc"
    monkeypatch.setattr(
        build,
        "build_image",
        lambda build_tree, out, *arguments, **keywords: out.write_bytes(b"x"),
    )
    image = native.image_path(tree)
    compiler.write_text("a newer compiler")  # same path, other file
    assert native.image_path(tree) != image


class Thread:
    """What native.thread_image reads of a thread."""

    def __init__(self, source, defines=None):
        self.source, self.defines, self.includes = source, defines or {}, ()

    def source_paths(self):
        return [self.source]

    def all_defines(self, programs=()):
        return self.defines


@pytest.fixture
def threads(tmp_path, monkeypatch):
    """(a thread whose source includes words.h beside it, that includes deep/er.h; the
    builds made); a build reads those three, and its image holds what they say."""
    tree = make_tree(tmp_path / "tree")
    monkeypatch.setenv(native.CACHE_VARIABLE, str(tmp_path / "cache"))
    folder = tmp_path / "a thread"
    (folder / "deep").mkdir(parents=True)
    source, words, deeper = names = [
        folder / name for name in ("t.c", "words.h", "deep/er.h")
    ]
    for path in names:
        path.write_text(path.name)
    built = []

    def fake(tree_, out, sources, includes=(), defines=(), listed=False):
        assert listed and source in sources
        built.append(out)
        read = f"{source} {folder}/deep/../words.h \\\n {deeper}"
        listed_as = read.replace("a thread", "a\\ thread")
        out.with_name("t.x280.d").write_text(f"{out.parent}/t.x280.o: {listed_as}\n")
        out.write_text("".join(p.read_text() for p in names) + str(defines))

    monkeypatch.setattr(build, "build_image", fake)
    return tree, source, words, deeper, built


def test_a_threads_image_is_of_the_files_it_was_built_from(threads):
    tree, source, words, deeper, built = threads
    first = native.thread_image(Thread(source), tree)
    assert native.thread_image(Thread(source), tree) == first and len(built) == 1
    for header in (words, deeper):
        before = header.read_text()
        header.write_text("another")
        changed = native.thread_image(Thread(source), tree)
        assert changed != first and "another" in changed.read_text()
        header.write_text(before)  # as at first: its image is there still
        count = len(built)
        assert native.thread_image(Thread(source), tree) == first
        assert len(built) == count
    other = native.thread_image(Thread(source, {"N": 2}), tree)
    assert other != first and "N=2" in other.read_text()


def test_a_threads_image_is_built_again_without_a_file_of_it(threads):
    tree, source, words, _, built = threads
    native.thread_image(Thread(source), tree, check=lambda: True)
    assert native.thread_image(Thread(source), tree, check=lambda: False).is_file()
    words.unlink()
    assert native.thread_image(Thread(source), tree, check=lambda: False) is None
    assert len(built) == 1


def test_an_interrupted_build_leaves_no_entry(tmp_path, monkeypatch):
    tree = make_tree(tmp_path / "tree")
    monkeypatch.setenv(native.CACHE_VARIABLE, str(tmp_path / "cache"))

    def interrupted(kind, tree_, out, source, includes=(), defines=()):
        out.write_bytes(b"half a module")
        raise KeyboardInterrupt

    monkeypatch.setattr(build, "build_cxx", interrupted)
    with pytest.raises(KeyboardInterrupt):
        native.module_path(tree)
    left = [path for path in (tmp_path / "cache").rglob("*") if path.is_file()]
    assert left == []
