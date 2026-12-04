use crate::{
    Map,
    err::{Context, Result},
    fit::Attribute,
    sim::{
        CVPolicy, GlobalProperties, IClamp, ModelType, Node, Probe, ReportInfo, Simulation,
        SonataSpikes,
    },
};
use anyhow::{anyhow, bail};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Bundle format. 2 introduced the split of spike data out of the model chunks
/// (`spike_chunk_dir`/`default_spike_set` in [Bundle], [SpikeChunk] files).
pub const BUNDLE_FORMAT: u32 = 2;

/// Format of manifest.cbor and addressing.cbor.
pub const SIDE_FORMAT: u32 = 2;

/// The cable-cell (`.acc`) format version we emit. Arbor's loader compares this
/// string *exactly* against its own `acc_version()` (`arborio/cableio.cpp`), so
/// it must track the targeted Arbor — as of Arbor 0.13.0-dev that is
/// `"0.10-dev"`. Nothing about the emitted syntax below the header is implied.
pub const ACC_VERSION: &str = "0.10-dev";

/// dat/ relative directory holding the spike sets.
pub const SPIKE_DIR: &str = "spikes";

/// name of the set `cantata build` writes
pub const DEFAULT_SET: &str = "default";

/// name of the manifest inside a spike directory
pub const MANIFEST: &str = "manifest.cbor";

/// name of the gid addressing export
pub const ADDRESSING: &str = "addressing.cbor";

// Resources to store in the output.

/// (src_gid, src_tag, tgt_tag, weight, delay)
type ConnectionData = (u32, u32, u32, f32, f32);
/// (location, variable, tag)
type ProbeData = (Option<String>, String, usize);
/// (x, y, z, mech, params, tag)
type SynapseData = (f32, f32, f32, String, Map<Box<str>, f64>, u32);
/// (location, delay, duration, current, tag)
type IClampData = (String, f64, f64, f64, u32);

/// Metadata about cell,
/// mostly info discarded during generation
#[derive(Debug, Serialize)]
pub struct CellMetaData {
    /// cell kind
    pub kind: String,
    /// population name
    pub population: String,
    /// cell type label
    pub type_id: u32,
    /// cell position coordinates
    pub position: (f64, f64, f64),
    /// cell rotation angles
    pub rotation: (f64, f64, f64),
}

impl CellMetaData {
    pub fn from(node: &Node) -> Self {
        let kind = match node.node_type.model_type {
            ModelType::Biophysical { .. } => String::from("biophys"),
            ModelType::Single { .. } => String::from("single"),
            ModelType::Point { .. } => String::from("point"),
            ModelType::Virtual { .. } => String::from("virtual"),
        };
        Self {
            population: node.pop.to_string(),
            kind,
            type_id: node.node_type.type_id,
            position: node.position,
            rotation: node.rotation,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CableGlobalProperties {
    pub celsius: f64,
    pub v_init: f64,
}

#[derive(Debug, Serialize)]
pub struct Bundle {
    /// bundle format version; readers must assert on it
    pub format: u32,
    /// end of simulation
    pub time: f64,
    /// time step
    pub time_step: f64,
    /// global number of cells
    pub size: usize,
    /// number of cells per chunk
    pub chunk_size: usize,
    /// if given, split CVs into segment of at most [um]
    pub max_cv_length: Option<f64>,
    /// spiking threshold
    pub spike_threshold: f64,
    /// cable cell global settings
    pub cable_cell_globals: Option<CableGlobalProperties>,
    /// cell kinds
    pub kinds: Vec<u32>,
    /// directory below dat/ holding the spike sets
    pub spike_chunk_dir: String,
    /// spike set a run uses unless told otherwise; empty if the bundle was
    /// built with --no-spikes
    pub default_spike_set: String,
    /// the reports declared in the simulation config, in file order; a chunk's
    /// probe tag `probe-N` indexes this list to find its sampling schedule.
    /// Absent from format-2 bundles written before up-sampling was wired.
    pub reports: Vec<ReportInfo>,
}

/// The bundle metadata a tool needs to *read* a bundle without deserializing
/// the full [Bundle].
#[derive(Debug, Deserialize)]
pub struct BundleHeader {
    /// Bundles written before spike sets existed carry no `format` field at all;
    /// that is format 1, so the version check below can report it properly
    /// instead of serde complaining about a missing field.
    #[serde(default = "legacy_bundle_format")]
    pub format: u32,
    pub size: usize,
    pub chunk_size: usize,
    pub kinds: Vec<u32>,
    #[serde(default)]
    pub spike_chunk_dir: Option<String>,
    #[serde(default)]
    pub default_spike_set: Option<String>,
}

fn legacy_bundle_format() -> u32 {
    1
}

impl Bundle {
    pub fn new(
        sim: &Simulation,
        chunk_size: usize,
        default_spike_set: &str,
        kinds: Vec<u32>,
    ) -> Self {
        let max_cv_length = match &sim.cv_policy {
            CVPolicy::Default => None,
            CVPolicy::MaxExtent(l) => Some(*l),
        };

        let cable_cell_globals =
            if let Some(GlobalProperties { celsius, v_init }) = sim.global_properties {
                Some(CableGlobalProperties { celsius, v_init })
            } else {
                None
            };

        Self {
            format: BUNDLE_FORMAT,
            time: sim.tfinal,
            time_step: sim.dt,
            max_cv_length,
            size: sim.size,
            chunk_size,
            cable_cell_globals,
            spike_threshold: sim.spike_threshold,
            kinds,
            spike_chunk_dir: SPIKE_DIR.to_string(),
            default_spike_set: default_spike_set.to_string(),
            reports: sim.report_table.clone(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct SimChunk {
    /// gid to morphology and acc ids
    /// this works as an index into the next two fields.
    pub cell_bio_ids: Map<u32, (u32, u32)>,
    /// acc index to name
    pub morphology: Vec<String>,
    /// morphology index to name
    pub decoration: Vec<String>,
    /// synapse data, cross-linked with incoming connections.
    /// Location, Synapse, Parameters, Tag
    /// May only be set iff kind==cable
    pub synapses: Map<u32, Vec<SynapseData>>,
    /// stimuli; May only be set iff kind==cable
    /// location, delay, duration, amplitude, tag
    pub current_clamps: Map<u32, Vec<IClampData>>,
    /// List of data exporters
    /// location, variable, tag. NOTE _could_ make variable an u32?!
    pub probes: Map<u32, Vec<ProbeData>>,
    /// Incoming connections as (src_gid, src_tag, tgt_tag, weight, delay)
    pub incoming_connections: Map<u32, Vec<ConnectionData>>,
    /// sparse map of gids to LIF cell descrption. Valid iff kind(gid) == LIF
    pub gid_to_lif: Map<u32, Map<String, f64>>,
    /// dense map of gids to metadata
    pub metadata: Vec<CellMetaData>,
    /// cell counts by kind
    pub count_by_kind: [u32; 3],
}

pub const KIND_CABLE: u32 = 0;
pub const KIND_LIF: u32 = 1;
pub const KIND_SOURCE: u32 = 2;

const SYNAPSES: &[(&str, &str)] = &[("exp2syn", "Exp2Syn")];

fn fudge_synapse_dynamics(old: &str) -> String {
    if let Some(rep) = SYNAPSES.iter().find(|p| p.0 == old) {
        rep.1
    } else {
        old
    }
    .to_string()
}

impl SimChunk {
    pub fn new(sim: &Simulation, start: usize, chunk_size: usize) -> Result<Self> {
        // Reverse lookup tables, used internally for uniqueness and index generation.
        let mut acc_to_cid = Map::new();
        let mut mrf_to_mid = Map::new();

        // Look up tables to write out
        let mut gid_to_meta = Vec::new();
        let mut cell_bio_ids = Map::new();
        let mut morphology = Vec::new();
        let mut decoration = Vec::new();
        let mut incoming_connections = Map::new();
        let mut synapses = Map::new();
        let mut current_clamps = Map::new();
        let mut probes = Map::new();
        let mut gid_to_lif = Map::new();
        let mut count_by_kind = [0; 3];

        for gid in start..std::cmp::min(start + chunk_size, sim.size) {
            let node = sim.reify_node(gid)?;
            let incoming_edges = sim.reify_edges(gid)?;
            gid_to_meta.push(CellMetaData::from(&node));
            if !incoming_edges.is_empty() {
                if matches!(node.node_type.model_type, ModelType::Biophysical { .. }) {
                    let mut inc = Vec::new();
                    let mut syn = Vec::new();
                    for (ix, edge) in incoming_edges.iter().enumerate() {
                        inc.push((
                            edge.src_gid,
                            0, // in our SONATA model, there is _one_ source on each cell.
                            ix as u32,
                            edge.weight,
                            edge.delay,
                        ));
                        let mech = edge.mech.as_ref().ok_or(anyhow!("Edge has no mechanism"))?;
                        let mech = fudge_synapse_dynamics(mech);
                        syn.push((
                            edge.target.0,
                            edge.target.1,
                            edge.target.2,
                            mech,
                            edge.dynamics.clone(),
                            ix as u32,
                        ));
                    }
                    incoming_connections.insert(gid as u32, inc);
                    synapses.insert(gid as u32, syn);
                } else {
                    let inc = incoming_edges
                        .iter()
                        .map(|e| {
                            (
                                e.src_gid,
                                0, // in our SONATA model, there is _one_ source on each cell.
                                0, e.weight, e.delay,
                            )
                        })
                        .collect::<Vec<_>>();
                    incoming_connections.insert(gid as u32, inc);
                };
            }
            match &node.node_type.model_type {
                ModelType::Biophysical {
                    model_template,
                    attributes,
                } => {
                    count_by_kind[KIND_CABLE as usize] += 1;
                    match model_template.as_ref() {
                        "ctdb:Biophys1.hoc" => {
                            let mid = if let Some(Attribute::String(mrf)) =
                                attributes.get("morphology")
                            {
                                if !mrf_to_mid.contains_key(mrf) {
                                    let mid = morphology.len();
                                    morphology.push(mrf.to_string());
                                    mrf_to_mid.insert(mrf.to_string(), mid);
                                }
                                mrf_to_mid[mrf]
                            } else {
                                bail!("GID {gid} is a biophysical cell, but has no morphology.");
                            };
                            let cid = if let Some(Attribute::String(fit)) =
                                attributes.get("dynamics_params")
                            {
                                let acc = fit;
                                if !acc_to_cid.contains_key(acc) {
                                    let cid = decoration.len();
                                    decoration.push(acc.to_string());
                                    acc_to_cid.insert(acc.to_string(), cid);
                                }
                                acc_to_cid[acc]
                            } else {
                                bail!(
                                    "GID {gid} is a biophysical cell, but has no dynamics_params."
                                );
                            };
                            cell_bio_ids.insert(gid as u32, (mid as u32, cid as u32));
                        }
                        acc if acc.starts_with("nml:") => {
                            let mid = if let Some(Attribute::String(mrf)) =
                                attributes.get("morphology")
                            {
                                if !mrf_to_mid.contains_key(mrf) {
                                    let mid = morphology.len();
                                    morphology.push(mrf.to_string());
                                    mrf_to_mid.insert(mrf.to_string(), mid);
                                }
                                mrf_to_mid[mrf]
                            } else {
                                bail!("GID {gid} is a biophysical cell, but has no morphology.");
                            };

                            let acc = acc.strip_prefix("nml:").unwrap();
                            if !acc_to_cid.contains_key(acc) {
                                let cid = decoration.len();
                                decoration.push(acc.to_string());
                                acc_to_cid.insert(acc.to_string(), cid);
                            };
                            let cid = acc_to_cid[acc];
                            cell_bio_ids.insert(gid as u32, (mid as u32, cid as u32));
                        }
                        t => bail!("Unknown model template <{t}> for gid {gid}"),
                    }
                }
                ModelType::Virtual { .. } => {
                    // Spike trains are no longer part of the model chunk; they
                    // live in the spike sets (see [SpikeChunk]). All that is
                    // left here is to count the source cell.
                    count_by_kind[KIND_SOURCE as usize] += 1;
                }
                ModelType::Point { model_template, .. } => {
                    count_by_kind[KIND_LIF as usize] += 1;
                    match model_template.as_ref() {
                        "nrn:IntFire1" => {
                            // Taken from nrn/IntFire1.mod and adapted to Arbor.
                            let mut params = Map::from([
                                ("cm".to_string(), 1.0),
                                ("U_neutral".to_string(), 0.0),
                                ("U_reset".to_string(), 0.0),
                                ("U_th".to_string(), 1.0), // NOTE IntFire1 do be weird.
                                ("U_0".to_string(), 0.0),
                                ("t_ref".to_string(), 5.0),
                                ("tau".to_string(), 10.0),
                            ]);
                            for (k, v) in node.dynamics.iter() {
                                match k.as_ref() {
                                    "tau" => params.insert("tau".to_string(), *v),
                                    "refrac" => params.insert("t_ref".to_string(), *v),
                                    _ => bail!(
                                        "Unknown parameter <{k}> for template IntFire1 at gid {gid}"
                                    ),
                                };
                            }
                            gid_to_lif.insert(gid as u32, params);
                        }
                        t => bail!("Unknown model template <{t}> for gid {gid}"),
                    }
                }
                mt => bail!("Cannot write ModelType {mt:?}"),
            }
        }

        for (gid, ics) in &sim.iclamps {
            if ((*gid as usize) < start) || ((*gid as usize) >= start + chunk_size) {
                continue;
            }
            let mut stim = Vec::new();
            for IClamp {
                amplitude_nA,
                delay_ms,
                duration_ms,
                tag,
                location,
            } in ics
            {
                stim.push((
                    location.clone(),
                    *delay_ms,
                    *duration_ms,
                    *amplitude_nA,
                    *tag as u32,
                ));
            }
            current_clamps.insert(*gid, stim);
        }

        for (gid, sim_probes) in &sim.reports {
            if ((*gid as usize) < start) || ((*gid as usize) >= start + chunk_size) {
                continue;
            }
            let mut prbs = Vec::new();
            for (ix, probe) in sim_probes.iter() {
                // tag index = index into Bundle::reports
                let ix = *ix;
                match probe {
                    Probe::CableVoltage(ls) => {
                        for l in ls {
                            prbs.push((Some(l.clone()), "voltage".into(), ix));
                        }
                    }
                    Probe::Lif => {
                        prbs.push((None, "voltage".into(), ix));
                    }
                    Probe::CableIntConc(ion, ls) => {
                        for l in ls {
                            prbs.push((Some(l.clone()), ion.clone(), ix));
                        }
                    }
                    Probe::CableState(var, ls) => {
                        for l in ls {
                            prbs.push((Some(l.clone()), var.clone(), ix));
                        }
                    }
                    Probe::CableExtConc(ion, ls) => {
                        for l in ls {
                            prbs.push((Some(l.clone()), ion.clone(), ix));
                        }
                    }
                }
            }
            probes.insert(*gid, prbs);
        }

        Ok(SimChunk {
            cell_bio_ids,
            morphology,
            decoration,
            synapses,
            probes,
            incoming_connections,
            count_by_kind,
            current_clamps,
            gid_to_lif,
            metadata: gid_to_meta,
        })
    }
}

// Spike sets.
//
// Spike data is *not* part of a [SimChunk]; it lives in
// `dat/<spike_chunk_dir>/<set>/chunk-{idx}.cbor`, one [SpikeChunk] per model
// chunk interval. A set is a complete replacement of all virtual schedules of a
// bundle, so switching the input spikes of a run costs a cheap re-export
// (`cantata spikes`) instead of a full rebuild.

/// Sparse spike trains of one chunk interval.
#[derive(Debug, Serialize)]
pub struct SpikeChunk {
    /// chunk index; must match the index in the file name
    pub chunk: u32,
    /// first gid of this interval
    pub start: u32,
    /// total number of spikes in this chunk
    pub count: u64,
    /// sparse map of gids to spike times [ms], ascending. Absent gid = silent
    /// source cell.
    pub gid_to_vrt: Map<u32, Vec<f64>>,
}

/// gid -> ascending spike times, resolved against a bundle's gid layout.
pub type SpikeGids = Map<u32, Vec<f64>>;

impl SpikeChunk {
    /// The trains of the interval `[start, start + len)` out of an already
    /// resolved (bundle-wide) spike map.
    pub fn new(chunk: usize, start: usize, len: usize, resolved: &SpikeGids) -> Self {
        let lo = start as u32;
        let hi = start.saturating_add(len) as u32;
        let gid_to_vrt: SpikeGids = resolved
            .range(lo..hi)
            .map(|(gid, times)| (*gid, times.clone()))
            .collect();
        let count = gid_to_vrt.values().map(|t| t.len() as u64).sum();
        Self {
            chunk: chunk as u32,
            start: lo,
            count,
            gid_to_vrt,
        }
    }
}

/// What a spike set was built against, and what it contains.
#[derive(Debug, Serialize, Deserialize)]
pub struct SpikeSetEntry {
    /// set name ("default", "trial-7", ...)
    pub name: String,
    /// binding: the bundle's chunk_size
    pub chunk_size: usize,
    /// binding: the bundle's cell count
    pub size: usize,
    /// number of chunk files written
    pub chunks: u32,
    /// total spikes in the set
    pub total_spikes: u64,
    /// SONATA spike files this was built from
    pub source_files: Vec<String>,
    /// informational only
    pub built_at: String,
}

/// `dat/<spike_chunk_dir>/manifest.cbor`
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct SpikeManifest {
    pub format: u32,
    pub sets: Map<String, SpikeSetEntry>,
}

/// gid bookkeeping of one node population, so that `(population, node_id)` can
/// be mapped to a gid without opening any model HDF5.
#[derive(Debug, Serialize, Deserialize)]
pub struct PopAddressing {
    pub name: String,
    /// first gid of this population
    pub start: u32,
    /// number of nodes
    pub size: u32,
    /// node_ids == 0..size
    pub identity: bool,
    /// the node_ids, iff !identity
    pub node_ids: Vec<u32>,
}

/// `dat/addressing.cbor`: the gid layout of a bundle.
#[derive(Debug, Serialize, Deserialize)]
pub struct Addressing {
    pub format: u32,
    pub pops: Vec<PopAddressing>,
}

/// [Addressing], made searchable.
#[derive(Debug)]
pub struct PopIndex {
    start: u32,
    size: u32,
    identity: bool,
    /// node_id -> gid, iff !identity
    ids: Map<u32, u32>,
}

impl PopIndex {
    fn new(pop: &PopAddressing) -> Self {
        let ids = if pop.identity {
            Map::new()
        } else {
            pop.node_ids
                .iter()
                .enumerate()
                .map(|(i, nid)| (*nid, pop.start + i as u32))
                .collect()
        };
        Self {
            start: pop.start,
            size: pop.size,
            identity: pop.identity,
            ids,
        }
    }

    /// The global id of `node_id` in this population, if it has one.
    pub fn resolve(&self, node_id: u32) -> Option<u32> {
        if self.identity {
            if node_id < self.size {
                Some(self.start + node_id)
            } else {
                None
            }
        } else {
            self.ids.get(&node_id).copied()
        }
    }
}

impl Addressing {
    /// Take a snapshot of a [Simulation]'s gid layout.
    pub fn new(sim: &Simulation) -> Result<Self> {
        let mut pops = Vec::with_capacity(sim.node_populations.len());
        for p in &sim.node_populations {
            let pop = &sim.node_lists[p.list_index].populations[p.pop_index];
            let size = pop.size as u32;
            let identity = pop.node_ids.iter().copied().eq(0..size);
            pops.push(PopAddressing {
                name: pop.name.to_string(),
                start: p.start as u32,
                size,
                identity,
                node_ids: if identity {
                    Vec::new()
                } else {
                    pop.node_ids.clone()
                },
            });
        }
        Ok(Self {
            format: SIDE_FORMAT,
            pops,
        })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let res: Self =
            read_cbor(path).with_context(|| format!("Reading addressing data from {path:?}"))?;
        if res.format != SIDE_FORMAT {
            bail!(
                "{path:?} is addressing format {}, cantata needs {}.",
                res.format,
                SIDE_FORMAT
            );
        }
        Ok(res)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        write_cbor(path, self)
    }

    /// population name -> searchable addressing.
    pub fn index(&self) -> Map<Box<str>, PopIndex> {
        self.pops
            .iter()
            .map(|p| (p.name.as_str().into(), PopIndex::new(p)))
            .collect()
    }

    pub fn names(&self) -> Vec<&str> {
        self.pops.iter().map(|p| p.name.as_str()).collect()
    }
}

/// Map SONATA spike trains (keyed by population) onto the gids of a bundle.
///
/// Everything here is a hard error: a spike input that does not line up with
/// the bundle means the config changed under the bundle, and silently dropping
/// those spikes would produce a plausible but wrong simulation.
pub fn spike_gids(addr: &Addressing, kinds: &[u32], spikes: &SonataSpikes) -> Result<SpikeGids> {
    let index = addr.index();
    let mut res = SpikeGids::new();
    for (set, trains) in &spikes.trains {
        let Some(pop) = index.get(set.as_ref()) else {
            bail!(
                "Spike input for node set <{set}> does not name a node population of this \
                 bundle; populations are {:?}",
                addr.names()
            );
        };
        for (node_id, times) in trains {
            let Some(gid) = pop.resolve(*node_id) else {
                bail!(
                    "Spike input for population <{set}> references node_id {node_id}, which is \
                     not in that population (gids {}..{}, {} nodes). Either the spike file or the \
                     bundle is wrong.",
                    pop.start,
                    pop.start + pop.size,
                    pop.size
                )
            };
            match kinds.get(gid as usize) {
                Some(&KIND_SOURCE) => {}
                Some(kind) => bail!(
                    "Spike input for population <{set}> targets node_id {node_id} (gid {gid}), \
                     which is cell kind {kind}, not a virtual cell (kind {KIND_SOURCE}). Spike \
                     inputs must target virtual cells."
                ),
                None => bail!(
                    "Spike input maps node_id {node_id} of <{set}> to gid {gid}, which \
                               is outside the bundle's {} cells.",
                    kinds.len()
                ),
            }
            res.insert(gid, times.clone());
        }
    }
    Ok(res)
}

/// Write one spike set into `spike_dir/<set>/`, replacing any previous
/// content, and return its manifest entry.
///
/// Chunk files with no spikes are not written; the reader defaults a missing
/// file (and a missing gid) to a silent source.
pub fn write_spike_set(
    spike_dir: &Path,
    set: &str,
    size: usize,
    chunk_size: usize,
    spikes: &SpikeGids,
    source_files: &[String],
) -> Result<SpikeSetEntry> {
    check_set_name(set)?;
    let dir = spike_dir.join(set);
    if dir.exists() {
        // Stale chunk files of a previous, larger export of the same name would
        // otherwise still be picked up by the reader.
        std::fs::remove_dir_all(&dir).with_context(|| format!("Clearing old spike set {dir:?}"))?;
    }
    std::fs::create_dir_all(&dir).with_context(|| format!("Creating spike set dir {dir:?}"))?;

    let n_chunks = size.div_ceil(chunk_size);
    let mut chunks = 0;
    let mut total_spikes = 0;
    for idx in 0..n_chunks {
        let chunk = SpikeChunk::new(idx, idx * chunk_size, chunk_size, spikes);
        if chunk.count == 0 {
            continue;
        }
        let path = dir.join(format!("chunk-{idx}.cbor"));
        write_cbor(&path, &chunk).with_context(|| format!("Writing spike chunk {path:?}"))?;
        chunks += 1;
        total_spikes += chunk.count;
    }
    Ok(SpikeSetEntry {
        name: set.to_string(),
        chunk_size,
        size,
        chunks,
        total_spikes,
        source_files: source_files.to_vec(),
        built_at: iso8601_utc_now(),
    })
}

/// Read `spike_dir/manifest.cbor`; an absent manifest is an empty one.
pub fn read_manifest(spike_dir: &Path) -> Result<SpikeManifest> {
    let path = spike_dir.join(MANIFEST);
    if !path.exists() {
        return Ok(SpikeManifest {
            format: SIDE_FORMAT,
            sets: Map::new(),
        });
    }
    let res: SpikeManifest =
        read_cbor(&path).with_context(|| format!("Reading spike manifest {path:?}"))?;
    if res.format != SIDE_FORMAT {
        bail!(
            "{path:?} is manifest format {}, cantata needs {}.",
            res.format,
            SIDE_FORMAT
        );
    }
    Ok(res)
}

/// Add/replace `entry` in `spike_dir/manifest.cbor`.
pub fn write_manifest(spike_dir: &Path, entry: SpikeSetEntry) -> Result<SpikeManifest> {
    std::fs::create_dir_all(spike_dir)
        .with_context(|| format!("Creating spike dir {spike_dir:?}"))?;
    let mut manifest = read_manifest(spike_dir)?;
    manifest.sets.insert(entry.name.clone(), entry);
    manifest.format = SIDE_FORMAT;
    write_cbor(&spike_dir.join(MANIFEST), &manifest)
        .with_context(|| format!("Writing spike manifest {spike_dir:?}"))?;
    Ok(manifest)
}

/// Write a manifest listing no sets, as `--no-spikes` does. The bundle *can*
/// carry spike sets, it just does not carry one yet.
pub fn write_empty_manifest(spike_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(spike_dir)
        .with_context(|| format!("Creating spike dir {spike_dir:?}"))?;
    let manifest = SpikeManifest {
        format: SIDE_FORMAT,
        sets: Map::new(),
    };
    write_cbor(&spike_dir.join(MANIFEST), &manifest)
        .with_context(|| format!("Writing spike manifest {spike_dir:?}"))
}

/// Set names go into a path, so they must not.
pub fn check_set_name(name: &str) -> Result<()> {
    if name.is_empty() {
        bail!("Spike set name must not be empty.");
    }
    if name.contains('/') || name.contains('\\') || name.contains("..") {
        bail!("Spike set name {name:?} must be a plain name, without path separators.");
    }
    Ok(())
}

/// CBOR to a file, with the same buffering the chunks use.
pub fn write_cbor<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<()> {
    let file = std::fs::File::create(path).with_context(|| format!("Creating {path:?}"))?;
    let writer = std::io::BufWriter::with_capacity(1024 * 1024, file);
    ciborium::into_writer(value, writer).with_context(|| format!("Writing {path:?}"))?;
    Ok(())
}

/// CBOR from a file.
pub fn read_cbor<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let file = std::fs::File::open(path).with_context(|| format!("Opening {path:?}"))?;
    let reader = std::io::BufReader::with_capacity(1024 * 1024, file);
    ciborium::from_reader(reader).with_context(|| format!("Parsing {path:?}"))
}

/// UTC timestamp, for informational use only.
fn iso8601_utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (days, clock) = (secs / 86_400, secs % 86_400);
    let (y, m, d) = civil_from_days(days as i64);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        clock / 3600,
        (clock % 3600) / 60,
        clock % 60
    )
}

/// Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}
