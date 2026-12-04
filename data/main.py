#!/usr/bin/env python3

import os
import re
import site
import subprocess as sp
import sys
import threading
from argparse import ArgumentParser
from collections import OrderedDict
from pathlib import Path

import numpy as np
from cbor2 import load as load_data

# process arguments
ap = ArgumentParser()
ap.add_argument(
    "-s",
    "--use-stats",
    action="store_true",
    default=False,
    help="Collect and print simulation statistics.",
)
ap.add_argument(
    "-t",
    "--use-times",
    action="store_true",
    default=False,
    help="Collect and print simulation timings.",
)
ap.add_argument(
    "-T", "--t-final", default=None, type=float, help="Override stop time in SONATA with T [ms]."
)
ap.add_argument("-m", "--use-mpi", action="store_true", default=False, help="Use MPI.")
ap.add_argument("-g", "--use-gpu", action="store_true", default=False, help="Use GPU.")
ap.add_argument(
    "-S",
    "--spikes",
    default=None,
    help="Spike set to run with: a set below dat/spikes/. Defaults to the set recorded in sim.cbor.",
)
ap.add_argument(
    "-Sd",
    "--spike-dir",
    default=None,
    help="Spike chunk directory outside the bundle, laid out like dat/spikes/<set>/.",
)
ap.add_argument(
    "--list-spikes",
    action="store_true",
    default=False,
    help="List the spike sets of this bundle and exit.",
)
ap.add_argument(
    "-R",
    "--reports",
    action="store_true",
    default=False,
    help="Wire up-sampling of the bundle's probes and write the samples to out/. "
    "Off by default: sampling costs one recorder per probe, and the output layout is not final.",
)
ap.add_argument(
    "--threads",
    default=None,
    type=int,
    help="Threads per rank. Default: Arbor's own answer (ARBENV_NUM_THREADS, else the cores it detects).",
)
ap.add_argument(
    "--budget",
    default=2048,
    type=int,
    metavar="MIB",
    help="Byte budget, in MiB, for decoded model chunks. 2048 (2 GiB) by default.",
)
ap.add_argument(
    "--spike-budget",
    default=16384,
    type=int,
    metavar="MIB",
    help="Byte budget, in MiB, for decoded spike-set chunks. 16384 (16 GiB) by default.",
)


class _Entry:
    """One per key. Created once, never replaced, frozen after done.set()."""

    __slots__ = ("done", "exc", "value", "weight")

    def __init__(self):
        self.done = threading.Event()
        self.value = None
        self.exc = None
        self.weight = 0


class ChunkRegistry:
    """Keyed, publish-once cache of chunk payloads.

    build(idx) must be a pure read of chunk idx; it is called at most once per key
    by whichever thread wins the election, and never under the lock.
    weight_of(value) returns the resident cost of a built payload, in the same
    units as budget.
    keep is a hard floor on the number of entries: eviction stops there even when
    over budget, because re-decoding a chunk that is still being consumed costs a
    whole decode per remaining cell.
    """

    def __init__(self, build, weight_of=lambda v: 1, budget=1 << 62, keep=1):
        self._build = build
        self._weight_of = weight_of
        self._budget = budget
        self._keep = max(1, keep)
        self._e = {}  # key -> _Entry, entries are never replaced
        self._order = OrderedDict()  # keys, oldest candidate first
        self._lock = threading.Lock()  # guards _e/_order/_bytes only
        self._bytes = 0
        self._pins = {}  # key -> refcount of explicit pins
        self.builds = 0  # observed by the stampede test

    def get(self, idx):
        e = self._e.get(idx)  # one dict lookup; this object IS the answer
        if e is None:
            e = self._claim(idx)
        if not e.done.is_set():
            e.done.wait()  # somebody else is building it
        if e.exc is not None:
            raise e.exc  # owner and waiter take this same route
        self._touch(idx)
        return e.value

    def get_gid(self, gid, chunk_size):
        """The recipe's shape: the registry knows keys, not gid arithmetic."""
        return self.get(gid // chunk_size)

    def _claim(self, idx):
        with self._lock:  # microseconds: elect, never build here
            e = self._e.get(idx)
            if e is not None:
                return e  # somebody else got there first
            e = self._e[idx] = _Entry()
            self._order[idx] = None
        try:
            e.value = self._build(idx)  # 20-250 ms, no lock held
            e.weight = self._weight_of(e.value)
        except BaseException as exc:  # includes KeyboardInterrupt
            e.exc = exc
        finally:
            e.done.set()  # publication barrier
        with self._lock:  # nothing mutates e after this point
            self._bytes += e.weight
            self.builds += 1
        self._retire(hot=idx)  # never evict what we are handing back
        return e

    def _touch(self, idx):
        """Refresh recency. A concurrent retire may already have dropped the
        key, which costs only an approximation of LRU order; assuming it is
        still there is a KeyError in the middle of a run."""
        with self._lock:
            if idx in self._order:
                self._order.move_to_end(idx)

    def _retire(self, hot=None):
        with self._lock:
            self._retire_locked(hot)

    def _retire_locked(self, hot=None):
        """Evict to the byte budget. Caller holds _lock. Entries that are not
        done, are pinned, or are the `hot` key being handed to a caller, are not
        candidates: re-decoding a chunk that is still being consumed costs a full
        decode per remaining cell."""
        room = len(self._order) - self._keep  # entries we may give back
        for idx in list(self._order):  # oldest first
            if room <= 0 or self._bytes <= self._budget:
                break
            e = self._e.get(idx)
            if e is None or not e.done.is_set() or self._pins.get(idx) or idx == hot:
                continue  # in flight, live, or hot
            del self._order[idx]
            del self._e[idx]
            self._bytes -= e.weight
            room -= 1

    class _Pin:
        def __init__(self, reg, idx):
            self.reg, self.idx = reg, idx

        def __enter__(self):
            with self.reg._lock:
                self.reg._pins[self.idx] = self.reg._pins.get(self.idx, 0) + 1
            return self.reg.get(self.idx)  # outside the lock: may build

        def __exit__(self, *exc):
            with self.reg._lock:
                if self.reg._pins[self.idx] > 1:
                    self.reg._pins[self.idx] -= 1
                else:
                    self.reg._pins.pop(self.idx, None)
                    self.reg._retire_locked()  # _lock is held: use the
                    #                                       # _locked variant, or the
                    #                                       # non-reentrant lock dies
            return False

    def pin(self, idx):
        """Hold a chunk against eviction for a span that spans several get()s."""
        return ChunkRegistry._Pin(self, idx)

    def stats(self):
        with self._lock:
            return {
                "entries": len(self._e),
                "bytes": self._bytes,
                "budget": self._budget,
                "builds": self.builds,
            }


EXPANSION = 8


def chunk_weight(chunk):
    return chunk.file_bytes * EXPANSION


# Cell kinds, must match cantata's KIND_CABLE / KIND_LIF / KIND_SOURCE.
KIND_CABLE = 0
KIND_LIF = 1
KIND_SOURCE = 2

# Bundle format that keeps spike data out of the model chunks.
BUNDLE_FORMAT = 2


class SpikeChunk(dict):
    """gid -> spike times [ms] of one chunk interval.

    Sparse: a gid that is not in here is a *silent* source cell, and so is a
    chunk file that does not exist at all. Carries its file size for the
    registry's byte budget.
    """

    def __init__(self, *args, **kwargs):
        dict.__init__(self, *args, **kwargs)
        self.file_bytes = 0


def load_spike_chunk(dirpath, idx, kinds):
    """Read <dirpath>/chunk-{idx}.cbor, dropping non-source gids."""
    path = Path(dirpath) / f"chunk-{idx}.cbor"
    if not path.exists():
        return SpikeChunk()
    with open(path, "rb") as fd:
        data = load_data(fd, read_size=1048576)
    sc = SpikeChunk(data["gid_to_vrt"])
    sc.file_bytes = os.path.getsize(path)
    # A set is exported against this bundle, so a gid that is not a source cell
    # means set/bundle mixup or an edited file. Losing those spikes must not be
    # silent.
    bad = [gid for gid in sc if gid >= len(kinds) or kinds[gid] != KIND_SOURCE]
    for gid in bad:
        del sc[gid]
    if bad:
        print(
            f"[WARN] spike chunk {idx}: dropped {len(bad)} gids (e.g. {bad[:5]}) that are not source cells in this bundle"
        )
    return sc


def spike_sets_of(dirpath):
    """set name -> manifest entry of a spike directory ({} if it has none)."""
    path = Path(dirpath) / "manifest.cbor"
    if not path.exists():
        return {}
    with open(path, "rb") as fd:
        return load_data(fd).get("sets", {}) or {}


def resolve_spike_set(here, chunk_dir, default_set, want, alt_dir):
    """(name, directory, manifest entry) of the set to run with.

    (None, None, None) means "no spikes at all": every source cell is silent.
    """
    if alt_dir:
        # A set outside the bundle; same layout, manifest optional.
        d = Path(alt_dir)
        if not d.is_dir():
            raise SystemExit(f"[ERROR] --spike-dir {d} does not exist.")
        return (want or str(d)), d, spike_sets_of(d).get(want) if want else None
    root = here / "dat" / chunk_dir
    name = want if want is not None else default_set
    if not name:
        print(
            "[spikes] this bundle carries no default spike set (--no-spikes build?); "
            "all source cells stay silent"
        )
        return None, None, None
    d = root / name
    if not d.is_dir():
        known = sorted(spike_sets_of(root)) or sorted(p.name for p in root.glob("*") if p.is_dir())
        raise SystemExit(
            f"[ERROR] no spike set '{name}' in {root}.\n"
            f"        available: {', '.join(known) if known else '(none)'}\n"
            f"        export one with: cantata spikes <simulation.json> {here} --set {name}"
        )
    return name, d, spike_sets_of(root).get(name)


REGISTRY = None
SPIKES = None


def _get_chunk(gid, chunk_size):
    return REGISTRY.get_gid(gid, chunk_size)


def read_int_dict(raw, key):
    res = raw[key]
    assert isinstance(res, dict), f"{key}: expected a dict, got {type(res).__name__}"
    return res


def read_dict(raw, key):
    """Null means "the config did not say", which is the same as empty."""
    res = raw[key]
    if res is None:
        return {}
    assert isinstance(res, dict), f"{key}: expected a dict or null, got {type(res).__name__}"
    return res


def read_array(raw, key):
    res = raw[key]
    assert isinstance(res, list), f"{key}: expected a list, got {type(res).__name__}"
    return res


def read_int(raw, key):
    res = raw[key]
    assert isinstance(res, int), f"{key}: expected an int, got {type(res).__name__}"
    return res


def read_float(raw, key, allow_none=False):
    res = raw[key]
    if res is None and allow_none:
        return None
    assert isinstance(res, (int, float)), (
        f"{key}: expected a number{' or null' if allow_none else ''}, got {type(res).__name__}"
    )
    return float(res)


class Chunk:
    def __init__(self, chunk, start, threshold):
        path = here / f"dat/chunk-{chunk}.cbor"
        with open(path, "rb") as fd:
            data = load_data(fd, read_size=1048576)
        self.file_bytes = os.path.getsize(path)

        # first gid in chunk
        self.start = start
        # gid -> (morphology id, acc id)
        self.gid_to_bio = read_int_dict(data, "cell_bio_ids")
        # gid -> lif cell data
        self.gid_to_lif = read_int_dict(data, "gid_to_lif")
        # morphology id -> morphology resource file
        self.mid_to_mrf = read_array(data, "morphology")
        # cell id -> decor file
        self.cid_to_acc = read_array(data, "decoration")
        # gid -> cell metadata
        self.gid_to_meta = read_array(data, "metadata")
        # gid -> incoming connections
        self.gid_to_inc = read_int_dict(data, "incoming_connections")
        # gid -> synapse
        self.gid_to_syn = read_int_dict(data, "synapses")
        # gid -> iclamps. NOTE must only be set if kind[gid] == cable
        self.gid_to_icp = read_int_dict(data, "current_clamps")
        # probes
        self.gid_to_prb = read_int_dict(data, "probes")
        # spiking threshold
        self.threshold = threshold

        del data


def report_name(reports, ix):
    """Directory name of probe tag `ix`, which indexes the bundle's report table.

    A tag beyond the table means a bundle written before `cantata build` recorded
    schedules (format 2 predates up-sampling); say so with a positional name
    rather than inventing a report.
    """
    if ix < len(reports):
        return reports[ix].get("name") or f"report-{ix}"
    return f"report-{ix}"


def report_schedule(reports, ix, t_stop, sim_dt):
    """(start, stop, dt) [ms] for probe tag `ix`, clamped to the run window.

    Declared values win. Beyond the table, fall back to the whole run at the
    simulation step: that is the schedule the runner can justify, as opposed to
    one it makes up.
    """
    if ix < len(reports):
        rep = reports[ix]
        start = float(rep.get("start", 0.0))
        stop = float(rep.get("stop", t_stop))
        dt = float(rep.get("dt", sim_dt))
    else:
        start, stop, dt = 0.0, t_stop, sim_dt
    if stop <= start:
        print(
            f"[WARN] report {ix} samples in the empty window [{start}, {stop}]; using the whole run"
        )
        start, stop = 0.0, t_stop
    return start, stop, max(dt, sim_dt)


def check_spike_set_binding(name, entry, n_cells, chunk_size):
    """Refuse a spike set that was exported against a different bundle shape.

    A spike set replaces *all* virtual schedules of a run, so it is bound to the
    (size, chunk_size) it was exported from. Both numbers belong in the message:
    with only one of them the user cannot tell which side moved.
    """
    if entry is None:
        return
    if entry["chunk_size"] != chunk_size or entry["size"] != n_cells:
        raise SystemExit(
            f"[ERROR] spike set '{name}' was exported against a bundle with "
            f"{entry['size']} cells at chunk size {entry['chunk_size']}; this bundle has "
            f"{n_cells} cells at chunk size {chunk_size}. Re-export the set or run the "
            "matching bundle."
        )


def default_threads():
    """Threads per rank, Arbor's own answer: arbenv takes ARBENV_NUM_THREADS and
    falls back to the cores it can detect. Hardcoding a core count made the
    runner assume somebody's particular machine."""
    try:
        return max(1, int(A.env.default_concurrency().threads))
    except Exception as exc:
        print(f"[WARN] arbenv default_concurrency() failed ({exc}); using 1 thread")
        return 1


# ============================================================================
# PURE SURFACE ENDS HERE.
#
# Everything above this marker must import nothing but the stdlib, numpy and
# cbor2, touch no arbor symbol, and execute nothing with side effects: that is
# what makes the runner's arithmetic (spike-set resolution, chunk arithmetic,
# output naming, spike-chunk filtering, bundle readers) unit-testable without
# arbor or a bundle, while keeping the runner a single file. tests/test_runner.py
# execs exactly this prefix; a test guards the boundary. Below it, `import arbor`
# and the argument parsing live, so importing this module as a script is the only
# way to run a simulation.
# ============================================================================


args = ap.parse_args()

t_final = args.t_final
have_timing = args.use_times
# --use-venv and --plot are gone from the parser; the plotting code went with
# them. The venv bootstrap below is left in place but unreachable: what it
# installs (arbor==<pinned>) is W2.6's to fix or delete once a release is cut,
# and until then the runner must use the interpreter it was started with.
have_venv = False
have_mpi = args.use_mpi
have_gpu = args.use_gpu
want_spike_set = args.spikes
want_spike_dir = args.spike_dir
list_spikes = args.list_spikes
want_reports = args.reports
want_threads = args.threads
budget = args.budget << 20
spike_budget = args.spike_budget << 20

# version meta data
cur_version = [0, 11, 0]
nxt_version = [0, 14, 0]
cur_version_str = f"{cur_version[0]}.{cur_version[1]}.{cur_version[2]}"
nxt_version_str = "nxt_version[0]}.{nxt_version[1]}.{nxt_version[2]}"

here = Path(__file__).parent

# Setup venv, if needed
if have_venv:
    env = here / ".env"
    if not Path(env).exists():
        print(f"No .env found, setting up {here}/.env")
        sp.run(
            f'bash -c "/usr/bin/env python3 -mvenv {env} && source {env}/bin/activate && pip3 install arbor=={cur_version_str} matplotlib numpy pandas cbor2"',
            shell=True,
            check=True,
        )

    # activate our env manually and ensure it's in front
    version = re.match(r"(\d+\.\d+)\..+", sys.version).group(1)
    site_packages = here / ".env" / "lib" / f"python{version}" / "site-packages"
    old_path = list(sys.path)
    site.addsitedir(site_packages)
    sys.real_prefix = sys.prefix
    sys.prefix = here
    sys.path[:0] = [item for item in list(sys.path) if item not in old_path] + sys.path

from collections import defaultdict
from time import perf_counter as pc

import arbor as A
import pandas as pd
from arbor import units as U

# check arbor version
ver = re.match(r"(\d+)\.(\d+)\.(\d+)(-\w+)?", A.__version__)
print(A.__version__)
print(A.config())
if ver:
    mj, mn, pt, sf = ver.groups()
    ver = [int(mj), int(mn), int(pt)]
    assert cur_version <= ver <= nxt_version, (
        f"Arbor {cur_version_str} <= version <= {nxt_version_str} is required, got {A.__version__}"
    )
else:
    print(f"Couldn't parse version {A.__version__}")
    # exit(-42)


def load_morphology(path):
    sfx = path.suffix
    if sfx == ".swc":
        try:
            res = A.load_swc_neuron(path)
            return res.morphology
        except Exception as _:
            pass
        try:
            res = A.load_swc_arbor(path)
            return res.morphology
        except Exception as _:
            raise RuntimeError(
                f"Could not load {path} as either NEURON or Arbor flavour."
            ) from None

    elif sfx == ".asc":
        return A.load_asc(path).morphology
    elif sfx == ".nml":
        nml = A.neuroml(path)
        if len(nml.morphology_ids()) == 1:
            return nml.morphology(nml.morphology_ids()[0]).morphology
        else:
            raise RuntimeError(f"NML file {path} contains multiple morphologies.")
    else:
        raise RuntimeError(f"Unknown morphology file type {sfx}")


class Timing:
    def __init__(self):
        self.timings = defaultdict(lambda: 0.0)
        self.times = defaultdict(lambda: 0.0)
        self.children = defaultdict(set)

    def tic(self, key):
        self.timings[key] -= pc()

    def toc(self, key):
        self.timings[key] += pc()

    def show_times(self, root, prefix):
        lbl = f"{' ' * prefix}* {root}"
        print(f"{lbl:<37}{self.times[root]:0.3f}")
        for child in self.children[root]:
            self.show_times(child, prefix + 2)

    def report(self):
        for path, time in self.timings.items():
            last = "Total"
            self.times[last] += time
            for k in path.split("/"):
                self.children[last].add(k)
                last = k
                self.times[k] += time
        print(
            """
Timings
==========
    """
        )
        self.show_times("Total", 0)


class TimingNull:
    def __init__(self):
        pass

    def tic(self, _):
        pass

    def toc(self, _):
        pass

    def report(self):
        pass


if have_timing:
    timing = Timing()
else:
    timing = TimingNull()

# The bundle is what `cantata build` decided, so a null is a *legal* answer for
# an optional key -- `max_cv_length` is null when the config has no `dL`, and
# `cable_cell_globals` when it has no `conditions`. Reading those strictly made a
# legal bundle die with a bare AssertionError. Where a null has no meaning the
# reader stays strict, but says which key it gave up on.
threads = want_threads or default_threads()
print(
    f"[cfg] threads={threads}{' (override)' if want_threads else ' (arbenv default)'}, "
    f"chunk budget={budget >> 20} MiB, spike budget={spike_budget >> 20} MiB",
    file=sys.stderr,
)


class recipe(A.recipe):
    def __init__(self):
        A.recipe.__init__(self)

        with open(here / "dat/sim.cbor", "rb") as fd:
            data = load_data(fd)

        fmt = data.get("format", 1)
        if fmt != BUNDLE_FORMAT:
            raise SystemExit(
                f"[ERROR] dat/sim.cbor is bundle format {fmt}, this cantata writes format "
                f"{BUNDLE_FORMAT}, which keeps spike data out of the model chunks. Rebuild the bundle."
            )

        # Some initial, global data
        self.N = read_int(data, "size")
        self.T = read_float(data, "time")
        self.dt = read_float(data, "time_step")
        self.threshold = read_float(data, "spike_threshold")
        self.chunk_size = read_int(data, "chunk_size")
        self.kinds = read_array(data, "kinds")

        # Probe tags index this table to find their schedule. Bundles written
        # before up-sampling was wired have no key at all, which falls back to
        # "sample like the simulation runs" instead of an assertion.
        self.reports = data.get("reports") or []
        assert isinstance(self.reports, list)

        # Which spikes do we run with? A spike set replaces *all* virtual
        # schedules of this bundle, so it is bound to its (size, chunk_size).
        self.spike_set, spike_dir, entry = resolve_spike_set(
            here,
            data.get("spike_chunk_dir", "spikes"),
            data.get("default_spike_set", ""),
            want_spike_set,
            want_spike_dir,
        )
        check_spike_set_binding(self.spike_set, entry, self.N, self.chunk_size)
        self.spike_dir = spike_dir
        self.spikes_total = 0  # spikes decoded from the set
        self.spike_chunks = 0  # spike chunk files decoded
        self.silent_sources = 0  # source cells with an empty schedule
        self._spike_lock = threading.Lock()

        # convert raw data into things we handle
        self.cable_props = A.neuron_cable_properties()
        properties = read_dict(data, "cable_cell_globals")
        self.cable_props.catalogue.extend(A.allen_catalogue(), "")
        if properties:
            self.cable_props.set_property(
                Vm=properties["v_init"] * U.mV, tempK=properties["celsius"] * U.Celsius
            )
        max_extent = read_float(data, "max_cv_length", allow_none=True)
        if max_extent:
            self.cv_policy = A.cv_policy_max_extent(max_extent * U.um)
        else:
            self.cv_policy = A.cv_policy_single()
        # clean-up...
        del data

        # caches some data
        self.mrfs = {}
        self.accs = {}

        self._load_lock = threading.Lock()  # -- CHANGED, see mrf_of/acc_of

        global REGISTRY, SPIKES
        cs = self.chunk_size
        thr = self.threshold
        REGISTRY = ChunkRegistry(
            build=lambda idx: Chunk(idx, idx * cs, thr),
            weight_of=chunk_weight,
            budget=budget,
            keep=2 * threads + 2,
        )

        # Spike sets are read exactly like model chunks: one file per chunk
        # interval, decoded once, shared between the building threads. keep=1:
        # access is per-gid, so pinning a chunk buys nothing, and the budget is
        # just the eviction safety valve for huge sets.
        kinds = self.kinds

        def build_spike_chunk(idx):
            if spike_dir is None:
                return SpikeChunk()
            sc = load_spike_chunk(spike_dir, idx, kinds)
            with self._spike_lock:
                if sc.file_bytes:
                    self.spike_chunks += 1
                self.spikes_total += sum(len(t) for t in sc.values())
            return sc

        SPIKES = ChunkRegistry(
            build=build_spike_chunk,
            # a decoded python list of floats costs ~4x the raw f64 payload
            weight_of=lambda sc: sc.file_bytes * 4,
            budget=spike_budget,
            keep=1,
        )

    def num_cells(self):
        return self.N

    def global_properties(self, kind):
        if kind == A.cell_kind.cable:
            return self.cable_props
        return None

    def resolve_sources(self):
        return False

    def cell_kind(self, gid):
        res = self.kinds[gid]
        return [A.cell_kind.cable, A.cell_kind.lif, A.cell_kind.spike_source][res]

    def schedule_of(self, ix):
        return report_schedule(self.reports, ix, self.T, self.dt)

    def name_of(self, ix):
        return report_name(self.reports, ix)

    def probes(self, gid):
        res = []
        chunk = _get_chunk(gid, self.chunk_size)
        if gid in chunk.gid_to_prb:
            kind = self.cell_kind(gid)
            for loc, var, tag in chunk.gid_to_prb[gid]:
                tag = f"probe-{tag}"
                if kind == A.cell_kind.cable:
                    loc = f'(on-components 0.5 (region "{loc}"))'
                    if var == "voltage":
                        res.append(A.cable_probe_membrane_voltage(loc, tag))
                    elif var.endswith("i"):
                        res.append(A.cable_probe_ion_int_concentration(loc, var[:-1], tag))
                    elif var.endswith("o"):
                        res.append(A.cable_probe_ion_ext_concentration(loc, var[:-1], tag))
                    else:
                        print(f"[UNSUPPORTED] Skipping cable probe: {var}.")
                elif kind == A.cell_kind.lif:
                    if var == "voltage":
                        res.append(A.lif_probe_voltage(tag))
                    else:
                        raise RuntimeError(f"Probing var={var} not yet implemented")
                else:
                    raise RuntimeError(f"Probing cell of kind={kind} not implemented")
        return res

    def make_cable_cell(self, gid):
        mrf, dec = self.load_cable_data(gid)
        chunk = _get_chunk(gid, self.chunk_size)
        # Find the soma center in the SWC coordinates
        ctr = "(support (on-components 0.5 (tag 1)))"
        off = A.morphology_provider(mrf).reify_locset(ctr)[0]
        pwl = A.place_pwlin(mrf)
        dp = pwl.at(off)
        swc_pos = A.isometry.translate(dp.x, dp.y, dp.z)

        # The position SONATA places the soma at
        meta = chunk.gid_to_meta[gid - chunk.start]

        x, y, z = meta["position"]
        son_ipos = A.isometry.translate(-x, -y, -z)

        # The rotation applied by SONATA
        xrot, yrot, zrot = meta["rotation"]
        son_irot = (
            A.isometry.rotate(-xrot, 1, 0, 0)
            * A.isometry.rotate(-yrot, 0, 1, 0)
            * A.isometry.rotate(-zrot, 0, 0, 1)
        )

        lbl = A.label_dict().add_swc_tags()
        if gid in chunk.gid_to_syn:
            max_ds = 0
            for x, y, z, synapse, params, tag in chunk.gid_to_syn[gid]:
                # undo SONATA transformations, shift into SWC coordinates
                u, v, w = swc_pos(son_irot(son_ipos((x, y, z))))
                loc, ds = pwl.closest(u, v, w)
                dec.place(
                    loc, A.synapse(synapse, [(k, v) for k, v in params.items()]), f"syn-{tag}"
                )
                max_ds = max(max_ds, ds)

            # Trip wire in the case a synapse deviates from the expected position
            if max_ds > 0.1:
                print(
                    f"[WARN] on cell {gid} a synapse (out of {len(chunk.gid_to_syn[gid])}) was displaced by {max_ds}um > 0.1um"
                )

        if gid in chunk.gid_to_icp:
            # `_tag`: the bundle still carries a probe tag per clamp, but place()
            # has no labelled i_clamp overload, so nothing consumes it (W2.1).
            for loc, delay, duration, amplitude, _tag in chunk.gid_to_icp[gid]:
                # NOTE place() has no labelled i_clamp overload -- a label here
                # is a TypeError, and the class is A.i_clamp, not A.iclamp.
                dec.place(
                    loc,
                    A.i_clamp(
                        tstart=delay * U.ms,
                        duration=duration * U.ms,
                        current=amplitude * U.nA,
                    ),
                )

        # NOTE in theory we could have more and in other places...
        dec.place(ctr, A.threshold_detector(self.threshold * U.mV), "src-0")

        # Try to determine whether NRN would use Nernst.
        # Arbor applies the Nernst rule globally, not per region.
        regs = {}
        for reg, item in dec.paintings():
            if reg not in regs:
                regs[reg] = {}
            if isinstance(item, A.density):
                try:
                    if item["gbar"] == 0:
                        continue
                except (IndexError, KeyError):
                    # A mechanism without `gbar` has no conductance to check.
                    # Measured on arbor 0.13.0-dev: indexing a field a mechanism
                    # does not have raises IndexError("no field gbar set"), not
                    # KeyError; both are caught because the answer is the same.
                    # What must NOT be caught is what the bare `except:` this
                    # replaced also swallowed: KeyboardInterrupt, on a loop over
                    # every painted region of every cell.
                    continue

                name = item.mech.name
                mech = self.cable_props.catalogue[name]
                for ion, data in mech.ions.items():
                    if ion not in regs[reg]:
                        # r_conc, w_conc, r_erev, w_erew
                        regs[reg][ion] = [False, False, False, False]
                    regs[reg][ion][0] |= data.read_int_con | data.read_ext_con
                    regs[reg][ion][1] |= data.write_int_con | data.write_ext_con
                    regs[reg][ion][2] |= data.read_rev_pot
                    regs[reg][ion][3] |= data.write_rev_pot
        for _reg, ions in regs.items():
            for ion, [rc, wc, rp, wp] in ions.items():
                if wc and rp and not wp:
                    dec.set_ion(
                        ion,
                        int_con=self.cable_props.ions[ion].internal_concentration * U.mM,
                        ext_con=self.cable_props.ions[ion].external_concentration * U.mM,
                        method=f"nernst/x={ion}",
                    )
                elif rc and rp and not wp:
                    # TODO Set eX once using Nernst
                    dec.set_ion(
                        ion,
                        int_con=self.cable_props.ions[ion].internal_concentration * U.mM,
                        ext_con=self.cable_props.ions[ion].external_concentration * U.mM,
                        method=f"nernst/x={ion}",
                    )

        return A.cable_cell(mrf, dec, lbl, self.cv_policy)

    def raw_connections_on(self, gid):
        chunk = _get_chunk(gid, self.chunk_size)

        if gid not in chunk.gid_to_inc:
            return []
        pol = A.selection_policy.round_robin
        return [
            A.raw_connection((src, 0), (f"syn-{tgt}", pol), w, max(d, self.dt) * U.ms)
            for src, lbl, tgt, w, d in chunk.gid_to_inc[gid]
        ]

    def make_lif_cell(self, gid):
        cell = A.lif_cell("src-0", "syn-0")
        chunk = _get_chunk(gid, self.chunk_size)
        data = chunk.gid_to_lif[gid]
        # setup the cell to adhere to NEURON's defaults
        cell.C_m = 0.6 * data["cm"] * U.pF
        cell.tau_m = data["tau"] * U.ms
        cell.E_L = data["U_neutral"] * U.mV
        cell.E_R = data["U_reset"] * U.mV
        cell.V_m = data["U_0"] * U.mV
        cell.V_th = data["U_th"] * U.mV
        cell.t_ref = data["t_ref"] * U.ms
        return cell

    def make_vrt_cell(self, gid):
        times = SPIKES.get_gid(gid, self.chunk_size).get(gid, ())
        if not times:
            with self._spike_lock:
                self.silent_sources += 1
        return A.spike_source_cell("src-0", A.explicit_schedule([t * U.ms for t in times]))

    def load_cable_data(self, gid):
        chunk = _get_chunk(gid, self.chunk_size)
        mid, cid = chunk.gid_to_bio[gid]
        if mid not in self.mrfs:
            mrf = load_morphology(here / "mrf" / chunk.mid_to_mrf[mid])
            with self._load_lock:
                self.mrfs.setdefault(mid, mrf)
        if cid not in self.accs:
            acc_ = A.load_component(here / "acc" / chunk.cid_to_acc[cid]).component
            with self._load_lock:
                self.accs.setdefault(cid, acc_)
        return self.mrfs[mid], A.decor(self.accs[cid])  # NOTE copy that decor!!

    def cell_description(self, gid):
        kid = self.kinds[gid]
        if kid == KIND_CABLE:
            return self.make_cable_cell(gid)
        elif kid == KIND_LIF:
            return self.make_lif_cell(gid)
        elif kid == KIND_SOURCE:
            return self.make_vrt_cell(gid)
        else:
            raise RuntimeError(f"Unknown kind {kid} for gid={gid}")


if list_spikes:
    with open(here / "dat/sim.cbor", "rb") as fd:
        bundle = load_data(fd)
    sets_root = here / "dat" / bundle.get("spike_chunk_dir", "spikes")
    sets = spike_sets_of(sets_root)
    print(
        f"spike sets in {sets_root} (bundle default: {bundle.get('default_spike_set') or 'none'}):"
    )
    for name, e in sorted(sets.items()):
        print(
            f"  {name:<16} {e['total_spikes']:>10} spikes in {e['chunks']:>5} chunks"
            f"  ({e['size']} cells, chunk size {e['chunk_size']}, {e['built_at']})"
        )
        for f in e["source_files"]:
            print(f"      {f}")
    if not sets:
        print("  (none; export one with `cantata spikes <simulation.json> . --set NAME`)")
    sys.exit(0)

timing.tic("build/recipe")
rec = recipe()
timing.toc("build/recipe")

timing.tic("build/simulation")

comm = None
if have_mpi:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD


def barrier():
    """MPI barrier, or nothing when running without MPI."""
    if comm:
        comm.Barrier()


gpu = None
if have_gpu:
    gpu = 0
    if comm:
        gpu = A.env.find_private_gpu(comm)

rank = comm.Get_rank() if comm else 0

ctx = A.context(gpu_id=gpu, mpi=comm, threads=threads)
print(ctx, file=sys.stderr)
barrier()

if A.config()["profiling"]:
    A.profiler_initialize(ctx)
mtr = A.meter_manager()
mtr.start(ctx)
barrier()
hnt = {A.cell_kind.cable: A.partition_hint(prefer_gpu=True, gpu_group_size=2500)}
ddc = A.round_robin_load_balance(rec, ctx, hnt)
# ddc = A.partition_load_balance(rec, ctx)
barrier()

sim = A.simulation(rec, context=ctx, domains=ddc)
timing.toc("build/simulation")

barrier()
timing.tic("build/sampling")
sim.record(A.spike_recording.local)
# Up-sampling is opt-in: it costs a recorder per probe and its output layout is
# still moving, so --reports turns on both the wiring here and the writing below.
handles = {}
if want_reports:
    for gid in range(rec.N):
        chunk = _get_chunk(gid, rec.chunk_size)
        for _loc, _var, ix in chunk.gid_to_prb.get(gid, []):
            addr = (gid, f"probe-{ix}")
            # probes() skips variables it cannot build; metadata is empty for a
            # probeset Arbor never registered, and sampling one yields nothing.
            if not sim.probe_metadata(addr):
                continue
            start, stop, dt = rec.schedule_of(ix)
            handles[addr] = (
                sim.sample(addr, A.regular_schedule(start * U.ms, dt * U.ms, stop * U.ms)),
                rec.name_of(ix),
            )
    print(f"[reports] sampling {len(handles)} probeset(s) from {len(rec.reports)} report(s)")
elif rec.reports:
    print(
        f"[NOTE] this bundle declares {len(rec.reports)} report(s); nothing is sampled "
        "without --reports."
    )
timing.toc("build/sampling")

barrier()
timing.tic("run")
mtr.checkpoint("model-init", ctx)

if t_final:
    print(f"[NOTE] overriding t-final={t_final}")
    T = 0
    while T < t_final:
        fn = f"spikes-rank-{rank}-time-{int(T)}.npz"
        T += 1000.0
        sim.run(T * U.ms, rec.dt * U.ms)
        print(f"Time={T:.1f} Rank={rank} Spikes={len(sim.spikes())}")
        np.save(fn, sim.spikes())
        sim.clear_samplers()
else:
    sim.run(rec.T * U.ms, rec.dt * U.ms)

barrier()
mtr.checkpoint("model-run", ctx)
report = A.meter_report(mtr, ctx)
if rank == 0:
    print(report)
timing.toc("run")

if rank == 0:
    print(
        f"[spikes] set={rec.spike_set}: {rec.spike_chunks} chunk files, "
        f"{rec.kinds.count(KIND_SOURCE)} source gids, {rec.silent_sources} silent, "
        f"{rec.spikes_total} spikes"
    )

if A.config()["profiling"]:
    with open(f"profile-{rank}.txt", "w") as fd:
        profile = A.profiler_summary()
        print(profile, file=fd)

timing.tic("output/spikes")
spikes = sim.spikes()
df = pd.DataFrame(
    {
        "time": spikes["time"],
        "gid": spikes["source"]["gid"],
        "lid": spikes["source"]["index"],
    }
)
# df["kind"] = df["gid"].map(lambda i: rec.gid_to_kid[i])
# df["population"] = df["gid"].map(lambda i: rec.gid_to_meta[i]["population"])
# df["type"] = df["gid"].map(lambda i: rec.gid_to_meta[i]["type_id"])
df.to_csv(here / "out" / "spikes.csv")
timing.toc("output/spikes")

timing.tic("output/samples")
for (gid, tag), (handle, name) in handles.items():
    dfs = []
    for data, meta in sim.samples(handle):
        if isinstance(meta, list):
            columns = list(map(str, meta))
        else:
            columns = [str(meta)]
        assert data.shape[1] == len(columns) + 1
        dfs.append(pd.DataFrame(data=data[:, 1:], columns=columns, index=data[:, 0]))
    if not dfs:
        print(f"[WARN] No data collected for tag '{tag}' on cell {gid}")
        continue
    df = pd.concat(dfs, axis=1)
    df.index.name = "t/ms"
    # One file per (report, cell). SONATA's one-file-per-report layout, and the
    # declared `file_name`/`output_dir`, are W2.5 -- still deferred.
    rep_dir = here / "out" / name
    rep_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(rep_dir / f"gid_{gid}.csv")

timing.toc("output/samples")

timing.report()
