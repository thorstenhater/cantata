#!/usr/bin/env python3

import os
from pathlib import Path
import subprocess as sp
import site
import sys
import re
import numpy as np
from argparse import ArgumentParser
import threading
from collections import OrderedDict


# process arguments
ap = ArgumentParser()
ap.add_argument(
    "-e",
    "--use-venv",
    action="store_true",
    default=False,
    help="Setup and use virtual env.",
)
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
ap.add_argument("-T", "--t-final", default=None, type=float, help="Override stop time in SONATA with T [ms].")
ap.add_argument("-m", "--use-mpi", action="store_true", default=False, help="Use MPI.")
ap.add_argument("-g", "--use-gpu", action="store_true", default=False, help="Use GPU.")
ap.add_argument(
    "-p",
    "--plot",
    action="store_true",
    default=False,
    help="Plot data in addition to storing.",
)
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


class _Entry:
    """One per key. Created once, never replaced, frozen after done.set()."""
    __slots__ = ("done", "value", "exc", "weight")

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
        self._e = {}                       # key -> _Entry, entries are never replaced
        self._order = OrderedDict()        # keys, oldest candidate first
        self._lock = threading.Lock()      # guards _e/_order/_bytes only
        self._bytes = 0
        self._pins = {}                    # key -> refcount of explicit pins
        self.builds = 0                    # observed by the stampede test

    def get(self, idx):
        e = self._e.get(idx)               # one dict lookup; this object IS the answer
        if e is None:
            e = self._claim(idx)
        if not e.done.is_set():
            e.done.wait()                  # somebody else is building it
        if e.exc is not None:
            raise e.exc                    # owner and waiter take this same route
        self._touch(idx)
        return e.value

    def get_gid(self, gid, chunk_size):
        """The recipe's shape: the registry knows keys, not gid arithmetic."""
        return self.get(gid // chunk_size)

    def _claim(self, idx):
        with self._lock:                   # microseconds: elect, never build here
            e = self._e.get(idx)
            if e is not None:
                return e                   # somebody else got there first
            e = self._e[idx] = _Entry()
            self._order[idx] = None
        try:
            e.value = self._build(idx)     # 20-250 ms, no lock held
            e.weight = self._weight_of(e.value)
        except BaseException as exc:       # includes KeyboardInterrupt
            e.exc = exc
        finally:
            e.done.set()                   # publication barrier
        with self._lock:                   # nothing mutates e after this point
            self._bytes += e.weight
            self.builds += 1
        self._retire()
        return e

    def _touch(self, idx):
        with self._lock:
            self._order.move_to_end(idx)

    def _retire(self):
        with self._lock:
            self._retire_locked()

    def _retire_locked(self):
        """Evict to the byte budget. Caller holds _lock. Entries that are not
        done, or are pinned, are not candidates: re-decoding a chunk that is
        still being consumed costs a full decode per remaining cell."""
        room = len(self._order) - self._keep              # entries we may give back
        for idx in list(self._order):                     # oldest first
            if room <= 0 or self._bytes <= self._budget:
                break
            e = self._e.get(idx)
            if e is None or not e.done.is_set() or self._pins.get(idx):
                continue                                  # in flight or pinned: live
            del self._order[idx]
            del self._e[idx]
            self._bytes -= e.weight
            room -= 1

    class _Pin:
        def __init__(self, reg, idx): self.reg, self.idx = reg, idx
        def __enter__(self):
            with self.reg._lock:
                self.reg._pins[self.idx] = self.reg._pins.get(self.idx, 0) + 1
            return self.reg.get(self.idx)                 # outside the lock: may build
        def __exit__(self, *exc):
            with self.reg._lock:
                if self.reg._pins[self.idx] > 1:
                    self.reg._pins[self.idx] -= 1
                else:
                    self.reg._pins.pop(self.idx, None)
                    self.reg._retire_locked()             # _lock is held: use the
                    #                                       # _locked variant, or the
                    #                                       # non-reentrant lock dies
            return False

    def pin(self, idx):
        """Hold a chunk against eviction for a span that spans several get()s."""
        return ChunkRegistry._Pin(self, idx)

    def stats(self):
        with self._lock:
            return {"entries": len(self._e), "bytes": self._bytes,
                    "budget": self._budget, "builds": self.builds}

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
        known = sorted(spike_sets_of(root)) or sorted(
            p.name for p in root.glob("*") if p.is_dir()
        )
        raise SystemExit(
            f"[ERROR] no spike set '{name}' in {root}.\n"
            f"        available: {', '.join(known) if known else '(none)'}\n"
            f"        export one with: cantata spikes <simulation.json> {here} --set {name}"
        )
    return name, d, spike_sets_of(root).get(name)


REGISTRY = None
SPIKES = None

def _get_chunk(gid, chunk_size, threshold):
    return REGISTRY.get_gid(gid, chunk_size)


args = ap.parse_args()

t_final = args.t_final
have_timing = args.use_times
have_stats = args.use_stats
have_venv = args.use_venv
have_mpi = args.use_mpi
have_gpu = args.use_gpu
have_plots = args.plot
want_spike_set = args.spikes
want_spike_dir = args.spike_dir
list_spikes = args.list_spikes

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
import arbor as A
from arbor import units as U
import pandas as pd
import matplotlib.pyplot as plt
from time import perf_counter as pc
from cbor2 import load as load_data
from math import ceil

# check arbor version
ver = re.match(r"(\d+)\.(\d+)\.(\d+)(-\w+)?", A.__version__)
print(A.__version__)
print(A.config())
if ver:
    mj, mn, pt, sf = ver.groups()
    ver = [int(mj), int(mn), int(pt)]
    assert (
        cur_version <= ver <= nxt_version
    ), f"Arbor {cur_version_str} <= version <= {nxt_version_str} is required, got {A.__version__}"
else:
    print(f"Couldn't parse version {A.__version__}")
    #exit(-42)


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
                f"Could load {path} neither as NEURON nor Arbor flavour."
            )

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
        lbl = f"{' '*prefix}* {root}"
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

def read_int_dict(raw, key):
    res = raw[key]
    assert isinstance(res, dict)
    return res


def read_dict(raw, key):
    res = raw[key]
    assert isinstance(res, dict)
    return res


def read_array(raw, key):
    res = raw[key]
    assert isinstance(res, list)
    return res


def read_int(raw, key):
    res = raw[key]
    assert isinstance(res, int)
    return res


def read_float(raw, key):
    res = raw[key]
    assert isinstance(res, float)
    return res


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

threads = 72
budget = 2 << 30 # 2 GB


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

        # Which spikes do we run with? A spike set replaces *all* virtual
        # schedules of this bundle, so it is bound to its (size, chunk_size).
        self.spike_set, spike_dir, entry = resolve_spike_set(
            here,
            data.get("spike_chunk_dir", "spikes"),
            data.get("default_spike_set", ""),
            want_spike_set,
            want_spike_dir,
        )
        if entry is not None and (
            entry["chunk_size"] != self.chunk_size or entry["size"] != self.N
        ):
            raise SystemExit(
                f"[ERROR] spike set '{self.spike_set}' was exported against a bundle with "
                f"{entry['size']} cells at chunk size {entry['chunk_size']}; this bundle has "
                f"{self.N} cells at chunk size {self.chunk_size}. Re-export the set or run the "
                "matching bundle."
            )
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
        max_extent = read_float(data, "max_cv_length")
        if max_extent:
            self.cv_policy = A.cv_policy_max_extent(max_extent*U.um)
        else:
            self.cv_policy = A.cv_policy_single()
        # clean-up...
        del data

        # caches some data
        self.mrfs = {}
        self.accs = {}

        self._load_lock = threading.Lock()    # -- CHANGED, see mrf_of/acc_of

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
            budget=16 << 30,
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

    def probes(self, gid):
        res = []
        chunk = _get_chunk(gid, self.chunk_size, self.threshold)
        if gid in chunk.gid_to_prb:
            kind = self.cell_kind(gid)
            for loc, var, tag in chunk.gid_to_prb[gid]:
                tag = f"probe-{tag}"
                if kind == A.cell_kind.cable:
                    loc = f'(on-components 0.5 (region "{loc}"))'
                    if var == "voltage":
                        res.append(A.cable_probe_membrane_voltage(loc, tag))
                    elif var.endswith("i"):
                        res.append(
                            A.cable_probe_ion_int_concentration(loc, var[:-1], tag)
                        )
                    elif var.endswith("o"):
                        res.append(
                            A.cable_probe_ion_ext_concentration(loc, var[:-1], tag)
                        )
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
        chunk = _get_chunk(gid, self.chunk_size, self.threshold)
        # Find the soma center in the SWC coordinates
        ctr = '(support (on-components 0.5 (tag 1)))'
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
        son_irot = A.isometry.rotate(-xrot, 1, 0, 0) * A.isometry.rotate(-yrot, 0, 1, 0) * A.isometry.rotate(-zrot, 0, 0, 1)

        lbl = A.label_dict().add_swc_tags()
        if gid in chunk.gid_to_syn:
            max_ds = 0
            for x, y, z, synapse, params, tag in chunk.gid_to_syn[gid]:
                # undo SONATA transformations, shift into SWC coordinates
                u, v, w = swc_pos(son_irot(son_ipos((x, y, z))))
                loc, ds = pwl.closest(u, v, w)
                dec.place(A.locset(loc), A.synapse(synapse, [(k, v) for k, v in params.items()]), f"syn-{tag}")
                max_ds = max(max_ds, ds)

            # Trip wire in the case a synapse deviates from the expected position
            if max_ds > 0.1:
                print(f"[WARN] on cell {gid} a synapse (out of {len(chunk.gid_to_syn[gid])}) was displaced by {max_ds}um > 0.1um")

        if gid in chunk.gid_to_icp:
            for loc, delay, duration, amplitude, tag in chunk.gid_to_icp[gid]:
                dec.place(
                    loc,
                    A.iclamp(
                        tstart=delay * U.ms,
                        duration=duration * U.ms,
                        current=amplitude * U.nA,
                    ),
                    f"ic-{tag}",
                )

        # NOTE in theory we could have more and in other places...
        dec.place(
            ctr, A.threshold_detector(self.threshold * U.mV), "src-0"
        )

        # Try to determine whether NRN would use Nernst.
        # Arbor applies the Nernst rule globally, not per region.
        regs = dict()
        for reg, item in dec.paintings():
            if reg not in regs:
                regs[reg] = dict()
            if isinstance(item, A.density):
                try:
                    if item["gbar"] == 0:
                        continue
                except:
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
        for reg, ions in regs.items():
            for ion, [rc, wc, rp, wp] in ions.items():
                if wc and rp and not wp:
                    dec.set_ion(
                        ion,
                        int_con=self.cable_props.ions[ion].internal_concentration
                        * U.mM,
                        ext_con=self.cable_props.ions[ion].external_concentration
                        * U.mM,
                        method=f"nernst/x={ion}",
                    )
                elif rc and rp and not wp:
                    # TODO Set eX once using Nernst
                    dec.set_ion(
                        ion,
                        int_con=self.cable_props.ions[ion].internal_concentration
                        * U.mM,
                        ext_con=self.cable_props.ions[ion].external_concentration
                        * U.mM,
                        method=f"nernst/x={ion}",
                    )

        return A.cable_cell(mrf, dec, lbl, self.cv_policy)

    def raw_connections_on(self, gid):
        chunk = _get_chunk(gid, self.chunk_size, self.threshold)

        if gid not in chunk.gid_to_inc:
            return []
        pol = A.selection_policy.round_robin
        return [
            A.raw_connection((src, 0), (f"syn-{tgt}", pol), w, max(d, self.dt) * U.ms)
            for src, lbl, tgt, w, d in chunk.gid_to_inc[gid]
        ]

    def make_lif_cell(self, gid):
        cell = A.lif_cell("src-0", "syn-0")
        chunk = _get_chunk(gid, self.chunk_size, self.threshold)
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
        return A.spike_source_cell(
            "src-0", A.explicit_schedule([t * U.ms for t in times])
        )

    def load_cable_data(self, gid):
        chunk = _get_chunk(gid, self.chunk_size, self.threshold)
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
    print(f"spike sets in {sets_root} (bundle default: {bundle.get('default_spike_set') or 'none'}):")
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

ctx = A.context(gpu_id=gpu, mpi=comm, threads=72)
print(ctx, file=sys.stderr)
barrier()

if A.config()["profiling"]:
    A.profiler_initialize(ctx)
mtr = A.meter_manager()
mtr.start(ctx)
barrier()
hnt = {A.cell_kind.cable: A.partition_hint(prefer_gpu=True, gpu_group_size=2500)}
ddc = A.round_robin_load_balance(rec, ctx, hnt)
#ddc = A.partition_load_balance(rec, ctx)
barrier()

sim = A.simulation(rec, context=ctx, domains=ddc)
timing.toc("build/simulation")

barrier()
timing.tic("build/sampling")
sim.record(A.spike_recording.local)
# Sampling is not wired up: bundle probes are read by the recipe, but nothing
# turns them into samplers yet. `handles` stays empty, so the output loop below
# is a no-op until that exists.
handles = {}
timing.toc("build/sampling")

barrier()
timing.tic("run")
mtr.checkpoint("model-init", ctx);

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
mtr.checkpoint("model-run", ctx);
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

    prof_fd = open(f'profile-{rank}.txt', 'w')
    profile = A.profiler_summary()
    print(profile, file=prof_fd)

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
for (gid, tag), handle in handles.items():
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
    df.to_csv(here / "out" / f"gid_{gid}-tag_{tag}.csv")

    if have_plots:
        fg, ax = plt.subplots()
        df.plot(ax=ax)
        fg.savefig(here / "out" / f"gid_{gid}-tag_{tag}.pdf")
        plt.close(fg)
timing.toc("output/samples")

timing.report()
