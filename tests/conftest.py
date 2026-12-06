"""Make the generated runner's pure surface importable without arbor.

data/main.py is one file on purpose: it is `include_str!`d into the binary and
written out next to a bundle, so it cannot become a package. Run as a script it
parses argv and imports arbor, which means `import main` is not an option for a
test that wants the chunk arithmetic. The file therefore carries a marker that
ends its PURE SURFACE, and these tests exec exactly that prefix in a private
namespace.

The boundary is itself under test (test_pure_surface_boundary), so the contract
cannot rot into "the tests happen to pass today".
"""

import importlib.abc
import pathlib

import pytest

MARKER = "# PURE SURFACE ENDS HERE."
RUNNER = pathlib.Path(__file__).resolve().parent.parent / "data" / "main.py"


def pure_prefix():
    """The text of data/main.py up to, but not including, the pure-surface marker."""
    src = RUNNER.read_text()
    assert src.count(MARKER) == 1, f"expected exactly one {MARKER!r} in data/main.py"
    cut = src.rfind("# ====", 0, src.index(MARKER))
    assert cut > 0, "pure-surface marker has no ==== rule above it"
    return src[:cut]


class _BlockModule(importlib.abc.MetaPathFinder):
    """Fail any import of `name`, so a test can prove a code path never needs it."""

    def __init__(self, name):
        self.name = name

    def find_spec(self, name, path=None, target=None):
        if name == self.name or name.startswith(self.name + "."):
            raise ImportError(f"{name} is blocked by this test")
        return None


@pytest.fixture
def block_arbor():
    blocker = _BlockModule("arbor")
    saved = {k: v for k, v in list(__import__("sys").modules.items()) if k == "arbor"}
    __import__("sys").modules.pop("arbor", None)
    __import__("sys").meta_path.insert(0, blocker)
    try:
        yield
    finally:
        __import__("sys").meta_path.remove(blocker)
        __import__("sys").modules.pop("arbor", None)
        __import__("sys").modules.update(saved)


@pytest.fixture(scope="session")
def script_text():
    """The whole runner, for the few assertions that must see the parts below the marker."""
    return RUNNER.read_text()


@pytest.fixture(scope="session")
def pure():
    """The arbor-free prefix of data/main.py, exec'd into a private namespace."""
    ns = {}
    exec(compile(pure_prefix(), "data/main.py [pure surface]", "exec"), ns)
    return ns
