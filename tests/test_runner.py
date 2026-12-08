"""Unit tests for the generated runner's pure surface (data/main.py).

The ids in each docstring (PY-n) are the test ids of ALPHA-DESIGN.md §5.8, so a
failure names the defect class it guards. Only the arbor-free part of the runner
is reachable here by design: what needs a live simulation stays an end-to-end
check (E2E) until CI has an arbor to install.
"""

import py_compile
import threading
import types

import cbor2
import pytest
from conftest import RUNNER, pure_prefix

# ---------------------------------------------------------------- boundary --


def test_pure_surface_is_importable_without_arbor(block_arbor):
    """PY-12 (part). The prefix must exec with arbor unimportable.

    This is the whole W2.9 contract: chunk arithmetic, set resolution, output
    naming and the bundle readers are testable with numpy and cbor2 alone, while
    the runner stays a single file.
    """
    ns = {}
    exec(compile(pure_prefix(), "data/main.py [pure surface]", "exec"), ns)
    for name in (
        "ChunkRegistry",
        "load_spike_chunk",
        "resolve_spike_set",
        "check_spike_set_binding",
        "report_name",
        "report_schedule",
        "ms_label",
        "spike_file_name",
        "interval_suffix",
        "probe_files",
        "_token",
        "OUTPUT_DIR",
        "read_dict",
        "read_float",
        "default_threads",
        "delay_floor",
        "clamp_delay",
        "delay_clamp_note",
        "DELAY_FLOOR_FACTOR",
        "INT_CONC_IONS",
        "EXT_CONC_IONS",
        "ap",
    ):
        assert name in ns, f"{name} left the pure surface"


def test_pure_surface_marker_and_imports():
    """PY-12 (part). Guard the line that the fixture cuts on."""
    src = RUNNER.read_text()
    prefix = pure_prefix()
    assert "import arbor" not in prefix
    assert "from arbor" not in prefix
    assert "parse_args(" not in prefix, "argv must not be parsed at import time"
    assert "import arbor as A" in src[src.index("# PURE SURFACE ENDS HERE.") :]


def test_runner_compiles():
    """PY-12. Today a syntax error in the generated runner reaches a user first."""
    py_compile.compile(str(RUNNER), doraise=True)


# ------------------------------------------------------- spike-set resolve --


def _spike_dir(root, name, entry=None):
    d = root / "dat" / "spikes" / name
    d.mkdir(parents=True)
    (d / "chunk-0.cbor").write_bytes(cbor2.dumps({"gid_to_vrt": {0: [1.0]}}))
    if entry is not None:
        (root / "dat" / "spikes" / "manifest.cbor").write_bytes(
            cbor2.dumps({"sets": {name: entry}})
        )
    return d


def test_resolve_spike_set_default_and_missing(pure, tmp_path, capsys):
    """PY-1. A name that isn't there lists what is; no default means all silent."""
    root = tmp_path / "bundle"
    _spike_dir(root, "default", {"size": 10, "chunk_size": 4})

    name, d, entry = pure["resolve_spike_set"](root, "spikes", "default", None, None)
    assert (name, entry["size"]) == ("default", 10)
    assert d.is_dir()

    with pytest.raises(SystemExit) as exc:
        pure["resolve_spike_set"](root, "spikes", "default", "nope", None)
    msg = str(exc.value)
    assert "no spike set 'nope'" in msg and "available: default" in msg

    name, d, entry = pure["resolve_spike_set"](root, "spikes", "", None, None)
    assert (name, d, entry) == (None, None, None)
    assert "no default spike set" in capsys.readouterr().out


def test_resolve_spike_set_external_directory(pure, tmp_path):
    """PY-1. -Sd points at a set outside the bundle; a bad path is a named error."""
    ext = tmp_path / "external-set"
    ext.mkdir()
    (ext / "manifest.cbor").write_bytes(
        cbor2.dumps({"sets": {"copy": {"size": 3, "chunk_size": 1}}})
    )
    name, d, entry = pure["resolve_spike_set"](tmp_path, "spikes", "", "copy", ext)
    assert (name, d, entry["size"]) == ("copy", ext, 3)

    with pytest.raises(SystemExit) as exc:
        pure["resolve_spike_set"](tmp_path, "spikes", "", None, tmp_path / "nowhere")
    assert "does not exist" in str(exc.value)


def test_spike_set_binding_refuses_mismatch(pure):
    """PY-2. A set exported against another (size, chunk_size) must name both."""
    pure["check_spike_set_binding"]("default", {"size": 8, "chunk_size": 4}, 8, 4)
    pure["check_spike_set_binding"]("default", None, 8, 4)  # no manifest: allowed

    with pytest.raises(SystemExit) as exc:
        pure["check_spike_set_binding"]("copy", {"size": 8, "chunk_size": 4}, 16, 4)
    msg = str(exc.value)
    assert "8 cells at chunk size 4" in msg and "16 cells at chunk size 4" in msg

    with pytest.raises(SystemExit) as exc:
        pure["check_spike_set_binding"]("copy", {"size": 8, "chunk_size": 2}, 8, 4)
    assert "chunk size 2" in str(exc.value) and "chunk size 4" in str(exc.value)


# -------------------------------------------------------------- chunk math --


def test_registry_gid_mapping(pure):
    """PY-5. The recipe's view must be exactly cantata's gid // chunk_size."""
    seen = []
    reg = pure["ChunkRegistry"](lambda i: seen.append(i) or i)
    for gid in (0, 1, 3, 4, 9, 12):
        reg.get_gid(gid, 4)
    assert sorted(set(seen)) == [0, 1, 2, 3]
    assert sorted(set(seen)) == sorted({g // 4 for g in (0, 1, 3, 4, 9, 12)})


def test_registry_builds_once_under_concurrency(pure):
    """PY-4. Eight threads arriving together elect one builder; the rest wait."""
    builds = []
    gate = threading.Barrier(8)

    def build(idx):
        builds.append(idx)
        threading.Event().wait(0.05)  # widen the election window
        return idx * idx

    reg = pure["ChunkRegistry"](build)
    out = {}

    def worker():
        gate.wait()
        out[threading.get_ident()] = reg.get(3)

    ts = [threading.Thread(target=worker) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert not any(t.is_alive() for t in ts), "a waiter never woke up"
    assert len(builds) == 1
    assert reg.builds == 1
    assert set(out.values()) == {9}


def test_registry_error_reaches_every_waiter(pure):
    """PY-4. A failing build is re-raised to later callers, not cached as empty."""
    boom = RuntimeError("unreadable chunk")

    reg = pure["ChunkRegistry"](lambda i: (_ for _ in ()).throw(boom))
    with pytest.raises(RuntimeError) as first:
        reg.get(0)
    with pytest.raises(RuntimeError) as second:
        reg.get(0)
    assert first.value is boom and second.value is boom


def test_registry_respects_the_keep_floor(pure):
    """PY-4. Eviction may go over budget but never below `keep` live entries."""
    reg = pure["ChunkRegistry"](lambda i: i, weight_of=lambda v: 10, budget=1, keep=3)
    for i in range(6):
        reg.get(i)
    assert reg.stats()["entries"] >= 3

    reg = pure["ChunkRegistry"](lambda i: i, weight_of=lambda v: 10, budget=1, keep=1)
    for i in range(6):
        reg.get(i)
    st = reg.stats()
    assert st["entries"] == 1 and st["bytes"] == 10
    assert reg.get(5) == 5  # the newest survived


def test_hot_entry_is_never_an_eviction_candidate(pure):
    """PY-4 regression: the entry being handed back used to be evictable.

    With a budget too small for two chunks and an older entry pinned, retire
    picked the *newest* entry as the victim; the caller then touched a key it had
    just built and died with a bare KeyError mid-run.
    """
    reg = pure["ChunkRegistry"](lambda i: i, weight_of=lambda v: 10, budget=1, keep=1)
    reg.get(0)
    with reg.pin(0):
        reg.get(1)  # retire(1) runs here: 0 is pinned, 1 is hot -> nothing evictable
        assert reg.stats()["entries"] == 2
    assert reg.stats()["entries"] == 1  # 0 unpins and goes, the hot one stays


def test_over_budget_soak_raises_nothing(pure):
    """PY-4. Threads racing an impossible budget must degrade, never throw."""
    errors = []
    reg = pure["ChunkRegistry"](lambda i: i, weight_of=lambda v: 1, budget=4, keep=2)

    def worker(seed):
        try:
            for n in range(40):
                assert reg.get((seed * 7 + n * 3) % 11) is not None
        except BaseException as exc:
            errors.append(exc)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for x in ts:
        x.start()
    for x in ts:
        x.join(30)
    assert not any(x.is_alive() for x in ts), "a get() never returned"
    assert errors == [], f"registry leaked {errors[:2]!r} to its callers"
    assert reg.stats()["entries"] <= 11


def test_registry_pinned_entry_survives(pure):
    """PY-4. A chunk being consumed is not an eviction candidate."""
    reg = pure["ChunkRegistry"](lambda i: i, weight_of=lambda v: 10, budget=1, keep=1)
    with reg.pin(0):
        for i in range(1, 5):
            reg.get(i)
        assert reg.get(0) == 0
    assert reg.stats()["entries"] == 1


def test_chunk_weight_uses_expansion(pure):
    """PY-3. Decoded spikes cost more than their file, by EXPANSION."""
    sc = pure["SpikeChunk"]({0: [1.0, 2.0]})
    sc.file_bytes = 4096
    assert pure["chunk_weight"](sc) == 4096 * pure["EXPANSION"]


# --------------------------------------------------------- spike-chunk reads --


def test_load_spike_chunk_missing_file_is_silence(pure):
    """PY-3. A chunk file that isn't there is an all-silent interval, not an error."""
    sc = pure["load_spike_chunk"]("/nonexistent-bundle", 7)
    assert dict(sc) == {} and sc.file_bytes == 0


def test_load_spike_chunk_takes_the_set_as_written(pure, tmp_path, capsys):
    """PY-3. What the set holds is what the run gets, with no per-chunk audit.

    `spike_gids` (src/gen.rs) refuses a target that is not a source cell before a set is
    ever written, so a per-chunk filter could only ever fire on a set borrowed from a
    *different* bundle through `--spike-dir`. That is a binding question, and answering it
    per chunk meant re-checking every honestly exported chunk: the filter and the warning
    it printed are gone. The borrowed case is what WP4's item covers -- a digest of the
    bundle's kinds in the set's manifest, compared once when the set is opened.
    """
    payload = {"gid_to_vrt": {0: [1.0], 1: [2.0], 9: [4.0]}}
    (tmp_path / "chunk-0.cbor").write_bytes(cbor2.dumps(payload))
    sc = pure["load_spike_chunk"](tmp_path, 0)
    assert sorted(sc) == [0, 1, 9]
    assert sc.file_bytes == (tmp_path / "chunk-0.cbor").stat().st_size
    assert capsys.readouterr().out == "", "reading a chunk must not print"


# ------------------------------------------------------------- null reads ----


def test_readers_tolerate_legal_null(pure):
    """PY-6. Null means "the config did not say", which is legal, not a crash."""
    assert pure["read_dict"]({"cable_cell_globals": None}, "cable_cell_globals") == {}
    assert pure["read_float"]({"max_cv_length": None}, "max_cv_length", True) is None
    assert pure["read_float"]({"max_cv_length": 20}, "max_cv_length") == 20.0
    assert pure["read_int_dict"]({"gid_to_lif": {}}, "gid_to_lif") == {}


def test_readers_name_the_key_they_rejected(pure):
    """PY-6/A1. A bare AssertionError told the user nothing about the bundle."""
    with pytest.raises(AssertionError) as exc:
        pure["read_float"]({"max_cv_length": "wide"}, "max_cv_length")
    assert "max_cv_length" in str(exc.value)
    with pytest.raises(AssertionError) as exc:
        pure["read_dict"]({"conditions": [1, 2]}, "conditions")
    assert "conditions" in str(exc.value) and "list" in str(exc.value)
    with pytest.raises(AssertionError) as exc:
        pure["read_int"]({"chunk_size": 4.5}, "chunk_size")
    assert "chunk_size" in str(exc.value)


# ------------------------------------------------------------ report names --


def test_report_name_follows_the_bundle(pure):
    """PY-9. Output is grouped by the declared report name, else positionally."""
    assert pure["report_name"]([{"name": "membrane_potential"}], 0) == ("membrane_potential")
    # `name` is a String in the writer (ReportInfo), so an empty key is the only
    # nameless case a bundle can carry. A tag beyond the table is not a case at all:
    # the table is required where the format is checked.
    assert pure["report_name"]([{"name": ""}], 0) == "report-0"


def test_report_schedule_uses_declared_window(pure):
    """PY-13. start/stop/dt come from the report, dt never below the solver step.

    All three keys are present in every entry: `read_reports` resolves an omitted
    one at build time, so the runner reads them, it does not default them.
    """
    reports = [
        {"start": 100.0, "stop": 200.0, "dt": 0.05},
        {"start": 0.0, "stop": 50.0, "dt": 0.1},
        {"start": 500.0, "stop": 100.0, "dt": 0.1},  # empty window
    ]
    assert pure["report_schedule"](reports, 0, 1000.0, 0.1) == (100.0, 200.0, 0.1)
    assert pure["report_schedule"](reports, 1, 1000.0, 0.1) == (0.0, 50.0, 0.1)
    assert pure["report_schedule"](reports, 2, 1000.0, 0.1) == (0.0, 1000.0, 0.1)


def test_empty_sampling_window_is_reported(pure, capsys):
    """PY-13. The fallback is visible; a silently-empty trace is a lost report."""
    pure["report_schedule"]([{"start": 500.0, "stop": 100.0, "dt": 0.1}], 0, 1000.0, 0.1)
    assert "empty window [500.0, 100.0]" in capsys.readouterr().out


# ------------------------------------------------------ machine assumptions --


def test_threads_and_budgets_come_from_flags(pure):
    """PY-11/W2.4. No hardcoded 72, and the 2 GiB default is a default."""
    ns = pure["ap"].parse_args([])
    assert (ns.budget, ns.spike_budget) == (2048, 16384)
    assert ns.reports is False  # W2.2: sampling is off unless asked for

    ns = pure["ap"].parse_args(["--budget", "512", "-R"])
    assert (ns.budget, ns.reports) == (512, True)
    # Thread count is deliberately not a flag: Arbor's own answer (default_threads,
    # tested next) is the only source, and ARBENV_NUM_THREADS already overrides it.
    assert "--threads" not in pure["ap"].format_help()
    assert "--use-venv" not in pure["ap"].format_help()


def test_threads_default_to_arbenv(pure, capsys):
    """PY-11/W2.4. The default is Arbor's answer, not a count from a laptop."""
    seen = {}

    class Concurrency:
        threads = 13

    class Env:
        def default_concurrency(self):
            seen["asked"] = True
            return Concurrency()

    pure["A"] = types.SimpleNamespace(env=Env())
    assert pure["default_threads"]() == 13
    assert seen.get("asked")

    class Broken:
        def default_concurrency(self):
            raise RuntimeError("no arbenv here")

    pure["A"] = types.SimpleNamespace(env=Broken())
    assert pure["default_threads"]() == 1
    assert "[WARN]" in capsys.readouterr().out


# ------------------------------------------------------------ output naming (W2.5)


def test_ms_label_is_file_name_safe_and_exponent_free(pure):
    ms = pure["ms_label"]
    assert ms(0) == "0" and ms(0.0) == "0"
    assert ms(3000.0) == "3000", "a trailing .0 is noise in a name"
    assert ms(0.1) == "0.1"
    assert ms(1e6) == "1000000", "not 1e+06"
    assert ms(2500.0) == "2500"
    assert ms(1e-9) == "0", "sub-microsecond times collapse; deterministic, not exotic"
    assert all(c.isalnum() or c in "._-" for c in ms(1.5e-5))


def test_spike_file_names_name_the_open_interval(pure):
    """PY-9. The name is the interval the file's spikes came from."""
    f = pure["spike_file_name"]
    assert f(0, 0, 3000.0) == "spikes-rank-0-time-0-3000.npy"
    assert f(3, 1000.0, 2000.0) == "spikes-rank-3-time-1000-2000.npy"
    # a clamped last interval is named for what it actually ran
    assert f(0, 2000.0, 2500.0) == "spikes-rank-0-time-2000-2500.npy"
    # distinct ranks never share a file, which is what removes last-writer-wins
    assert f(0, 0, 100.0) != f(1, 0, 100.0)
    # and distinct intervals never share one either
    assert f(0, 0, 100.0) != f(0, 100.0, 200.0)


def test_a_sliced_sample_file_names_its_own_interval(pure):
    """PY-9. A slice's sample file must not claim the whole run."""
    s = pure["interval_suffix"]
    assert s(0, 3000.0) == "-time-0-3000"
    assert s(2000.0, 2500.0) == "-time-2000-2500"
    stem = "report-gid-0-probe-voltage.npz"
    assert stem[: -len(".npz")] + s(1000.0, 2000.0) + ".npz" == (
        "report-gid-0-probe-voltage-time-1000-2000.npz"
    )


def test_one_probe_variable_of_one_cell_is_one_file(pure):
    names = pure["probe_files"]([(0, 0, "voltage")])
    assert names == {(0, 0, "voltage"): "report-gid-0-probe-voltage.npz"}
    # the split is deliberate: a spike record array names its own fields, so it is a
    # bare .npy, while samples need three named arrays to be readable at all
    assert pure["spike_file_name"](0, 0, 1).endswith(".npy")


def test_two_reports_of_one_variable_on_one_cell_do_not_share_a_file(pure):
    """PY-9. The suffixed pair beats one file silently overwritten by the other."""
    names = pure["probe_files"]([(0, 0, "voltage"), (0, 1, "voltage"), (0, 2, "ca")])
    assert names[(0, 0, "voltage")] == "report-gid-0-probe-voltage-report-0.npz"
    assert names[(0, 1, "voltage")] == "report-gid-0-probe-voltage-report-1.npz"
    # a variable with one report behind it keeps the plain name
    assert names[(0, 2, "ca")] == "report-gid-0-probe-ca.npz"
    assert len(set(names.values())) == len(names)


def test_a_probe_listed_once_per_location_is_one_file(pure):
    entries = [(5, 0, "voltage")] * 3  # three locations, one probeset
    assert len(pure["probe_files"](entries)) == 1


def test_cells_and_variables_do_not_collide(pure):
    names = pure["probe_files"]([(1, 0, "voltage"), (1, 1, "ca"), (2, 0, "voltage")])
    assert len(set(names.values())) == 3
    assert names[(2, 0, "voltage")] == "report-gid-2-probe-voltage.npz"


def test_probe_variables_are_sanitised_into_the_name(pure):
    assert pure["_token"]("ion ca") == "ion_ca"
    assert pure["_token"]("a/b") == "a_b"
    assert pure["_token"]("m__gating.var-1") == "m__gating.var-1"
    assert list(pure["probe_files"]([(0, 0, "ion ca")]).values()) == [
        "report-gid-0-probe-ion_ca.npz"
    ]


def test_the_venv_bootstrap_stays_dropped(script_text):
    """W2.6 (guard): the venv bootstrap is gone, and half of it must not creep back.

    The `if have_venv:` body was deleted together with its flag and the two imports it
    used (`import site`, `import subprocess`). Restoring the body without the imports is
    a NameError on a path nothing else exercises, so all four names are pinned absent.
    """
    for gone in ("\nhave_venv", "if have_venv:", "import site", "import subprocess"):
        assert gone not in script_text, gone


def test_the_output_directory_is_the_runners_own(pure):
    """PY-9. SONATA's output_dir is ignored, so the name is a constant."""
    assert pure["OUTPUT_DIR"] == "out"


# ------------------------------------------------------------ delay floor (W1.10)


def test_the_delay_floor_is_two_timesteps(pure):
    """W1.10. Arbor's floor is 2*dt, not the dt the runner used to clamp to."""
    assert pure["DELAY_FLOOR_FACTOR"] == 2
    assert pure["delay_floor"](0.1) == 0.2
    assert pure["delay_floor"](0.025) == 0.05


def test_a_delay_at_one_timestep_is_raised(pure):
    """W1.10: `max(d, dt)` was the value Arbor refuses.

    Measured on 0.13.0-dev: a bundle with delay 0.1 at dt 0.1 fails to build, delay
    0.2 at the same dt builds, and delay 0.1 builds once dt is 0.05. The old clamp
    produced exactly the failing value, so a model with any delay at or below the
    timestep could not be run at all.
    """
    clamp = pure["clamp_delay"]
    assert clamp(0.1, 0.1) == (0.2, True)
    assert clamp(0.05, 0.1) == (0.2, True)
    assert clamp(0.0, 0.1) == (0.2, True), "a zero delay is raised, never dropped"


def test_a_delay_at_or_above_the_floor_is_the_models_own(pure):
    """W1.10: SONATA owns the delay, so the floor only ever raises."""
    clamp = pure["clamp_delay"]
    assert clamp(0.2, 0.1) == (0.2, False), "exactly on the floor must not move"
    assert clamp(0.3, 0.1) == (0.3, False)
    assert clamp(1.5, 0.025) == (1.5, False)


def test_the_delay_note_counts_the_connections_it_raised(pure):
    """W1.10: one line per run, and it says how many connections moved."""
    note = pure["delay_clamp_note"]
    assert note(0, 3000, 0.1) is None, "nothing moved, so nothing is said"
    line = note(1000, 3000, 0.1)
    assert "1000 of 3000" in line
    assert "2*dt" in line and "0.2" in line
    assert "dt = 0.1" in line, line


def test_the_delay_floor_is_applied_where_connections_are_built(script_text):
    """W1.10 (guard): the clamp is in the connection builder, and is said once.

    The tally itself needs a bundle, so what is pinned here is the wiring: the
    connection path calls clamp_delay, the old floor is gone from the file, and
    exactly one place reports the tally.
    """
    start = script_text.index("def raw_connections_on")
    body = script_text[start : script_text.index("\n    def ", start)]
    assert "clamp_delay(" in body, "connections must be built at the floored delay"
    assert "max(d, self.dt)" not in script_text, "the old floor must not creep back"
    assert script_text.count("delay_clamp_note(") == 2, "one def, one call"


# ------------------------------------------------------------- W1.7 reports --


def test_the_report_variable_tables_are_the_names_the_ruling_names(pure):
    """W1.7: the six ion names, decoded as names and not as suffixes.

    SONATA asks for a mechanism variable and Arbor for a probe kind: `cai` is
    calcium inside the cell, `cao` is calcium outside it. Reading the last letter
    made `cai` correct by accident and every other name a guess.
    """
    assert pure["INT_CONC_IONS"] == {"cai": "ca", "nai": "na", "ki": "k"}
    assert pure["EXT_CONC_IONS"] == {"cao": "ca", "nao": "na", "ko": "k"}


def test_the_two_probe_tables_name_the_same_variables(pure):
    """W1.7 (contract): src/sim.rs and data/main.py must accept the same names.

    The build side refuses what it cannot name, and the runner names a report's
    output file with the same spelling. If either table grows on its own, a bundle
    reaches probes() carrying a variable the runner cannot build.
    """
    rust = (RUNNER.parent.parent / "src" / "sim.rs").read_text()
    body = rust[rust.index("fn parse_probe") :]
    body = body[: body.index("\nfn ", 1)]

    def names_on(arm):
        """The quoted names on the left of an arm's `=>` — its patterns."""
        return set(arm.split("=>")[0].split('"')[1::2])

    internal = next(line for line in body.splitlines() if '=> "internal"' in line)
    external = next(line for line in body.splitlines() if '=> "external"' in line)
    voltage = next(line for line in body.splitlines() if 'matches!(variable_name, "v"' in line)
    assert names_on(internal) == set(pure["INT_CONC_IONS"]), internal
    assert names_on(external) == set(pure["EXT_CONC_IONS"]), external
    assert names_on(voltage) == {"v", "V_m"}, voltage
    assert not set(pure["INT_CONC_IONS"]) & set(pure["EXT_CONC_IONS"]), "one name, one side"


def test_no_probe_is_guessed_from_its_suffix_and_none_are_skipped(script_text):
    """W1.7 (guard): the runner looks names up; the writer refuses the rest.

    `[UNSUPPORTED] Skipping cable probe` is the silent drop this item exists to
    remove: the run went on, the report wrote nothing, and one line on stderr was
    all anyone saw. 17 `V_m` reports in the corpus were lost that way. The refusal
    is now `parse_probe`'s job at build time, so what is pinned here is that the
    runner never went back to guessing, and never went back to printing.
    """
    start = script_text.index("def probes(self")
    body = script_text[start : script_text.index("\n    def ", start)]
    assert "var.endswith" not in body, "the suffix rule must stay gone"
    assert 'endswith("i")' not in script_text and 'endswith("o")' not in script_text
    assert "elif var in INT_CONC_IONS:" in body and "elif var in EXT_CONC_IONS:" in body
    assert "var[:-1]" not in script_text, "the ion is looked up, not sliced off"
    assert "[UNSUPPORTED]" not in script_text, "a skipped probe must not come back as a print"


def test_the_probe_dispatch_reads_the_bundle_and_does_not_audit_it(script_text):
    """W1.7/W1.18 (guard): a check belongs at build, so the runner must not repeat it.

    `parse_probe` (src/sim.rs) is the only source of a variable name, and
    `check_probe_matches_cells` refuses a probe whose shape the cell in front of it cannot
    answer -- a spike source gets no probe at all. The runner's twin raises went in with
    the check they made redundant and are now gone: they could only fire on a stale or
    hand-written bundle, and staleness is closed once when a bundle is opened (WP4's build
    stamp), not once per probe per cell. The locset is still built from the cell kind,
    which is precisely why the build-side pairing is what has to stay right.
    """
    start = script_text.index("def probes(self")
    body = script_text[start : script_text.index("\n    def ", start)]
    for gone in (
        "carries no location",
        "has no compartments to name",
        "not implemented",
    ):
        assert gone not in body, f"{gone!r} re-checks what the writer already refused"
    assert "check_probe_matches_cells" in body, "say where the pairing is enforced instead"
