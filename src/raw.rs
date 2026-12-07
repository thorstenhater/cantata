use std::{
    fs::File,
    path::{Path, PathBuf},
    str::FromStr,
};

use crate::{
    Map,
    err::{Context, Result, anyhow, bail},
    sup::{Components, Manifest, resolve_manifest},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

// Raw SONATA types
// Used to ingest simulation.json files.

/// default=true
fn yes() -> bool {
    true
}

/// default=false
fn no() -> bool {
    false
}

/// default=0.0
fn zero() -> f64 {
    0.0
}

/// To extract a list or a singleton value, i.e.
///   x: []        => Nil
///   y: foo       => One(foo)
///   z: [a, b, c] => Many([a, b, c])
#[derive(Debug, Deserialize, Serialize, Default)]
#[serde(untagged, deny_unknown_fields)]
enum MaybeVec<T> {
    #[default]
    Nil,
    One(T),
    Many(Vec<T>),
}

impl<T> From<MaybeVec<T>> for Vec<T> {
    fn from(value: MaybeVec<T>) -> Self {
        match value {
            MaybeVec::Nil => Vec::new(),
            MaybeVec::One(v) => vec![v],
            MaybeVec::Many(vs) => vs,
        }
    }
}

fn maybe_vec<'a, S: serde::Deserializer<'a>, T: Deserialize<'a>>(
    ser: S,
) -> Result<Vec<T>, S::Error> {
    let v = MaybeVec::<T>::deserialize(ser)?;
    Ok(v.into())
}

/// Simulation proceeds in blocks, either a count of steps, or a time interval
#[derive(Debug, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub enum TimeBlock {
    #[default]
    None,
    #[serde(rename = "nsteps_block")]
    Steps(u32),
    #[serde(rename = "tsteps_block")]
    Time(f64),
}

/// How to run the simulation / Timestepping
#[derive(Debug, Deserialize, Serialize)]
pub struct Run {
    /// Begin of simulation [ms]
    #[serde(default = "zero")]
    pub tstart: f64,
    /// End of simulation [ms]
    pub tstop: f64,
    /// Timestep [ms]
    pub dt: f64,
    /// maximum CV length [um]
    /// If not given, models or simulators choose
    /// May be overwritten downstream
    #[serde(rename = "dL")]
    pub dl: Option<f64>,
    /// Spiking threshold [mV]
    /// If not given, models or simulators choose
    /// May be overwritten downstream
    pub spike_threshold: Option<f64>,
    /// time blocking
    #[serde(default)]
    pub block: TimeBlock,
    /// Seed for PRNG
    pub random_seed: Option<u32>,
    // NOTE There's some ignored fields here:
    // * block_run
    // * block_size
    // * overwrite_output_dir
}

/// Physical conditions
#[derive(Debug, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields, untagged)]
pub enum Conditions {
    /// None given, just use whatever
    #[default]
    None,
    /// For NEURON/Arbor
    Detailled { celsius: f64, v_init: f64 },
    /// Unused
    LGN {
        jitter_lower: f64,
        jitter_upper: f64,
    },
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Waveform {
    shape: String,
    /// delay [ms]
    del: f64,
    /// amplitude [??]
    amp: f64,
    /// duration [ms]
    dur: f64,
    /// frequency
    freq: f64,
}

/// A node set specifies subsets of cells that act as targets for different
/// reports or stimulations, or can also be used to name and define the target
/// subpopulation to simulate.
///
/// Simple nodesets are defined using a dictionary of node attributes and
/// attribute values. An attribute value can be either a scalar (number, string,
/// bool) or an array of scalars.
///
/// ```text
/// "basic_nodeset": {
///     "<Property_Key1>": "<Prop_Val_11>"
///     "<Property_Key2>": ["<Prop_Val_21>", "<Prop_Val_22>", ...],
/// },
/// ```
///
/// Each entry specifies a rule. For scalar attributes a node matches if the
/// value of its attribute matches the value in the entry. For arrays, a node
/// matches if its value matches any of the values in the array. A node is part
/// of a node set if it matches all the rules in the node set definition
/// (logical AND).
///
/// Compound node sets are declared as an array of node sets names, where each
/// name may refer to another compound node set or a basic node set. The final
/// node set is the union of all the node sets in the array.
///
/// ```text
/// "compound_node_set": [<Basic_Node_Set_1>, <Compound_Node_Set_M>, ...],
/// ...
/// ```
///
/// Two special attributes are allowed in the key-value pairs of basic node
/// sets. The first one is "population", this attribute refers to the node
/// populations to be considered. Node populations and their names are
/// implicitly defined in the Node Set namespace, and needn’t be declared
/// explicitly.
///
/// An Example of a Node Set File:
///
/// ```json
/// {
///     "bio_layer45": {
///         "model_type": "biophysical",
///         "location": ["layer4", "layer5"]
///     },
///     "V1_point_prime": {
///         "population": "biophysical",
///         "model_type": "point",
///         "node_id": [1, 2, 3, 5, 7, 9, ...]
///     },
///     "combined": ["bio_layer45", "V1_point_prime"]
/// }
/// ```
#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum NodeSet {
    Name(String),
    Basic {
        population: Option<String>,
        #[serde(flatten)]
        rules: Map<String, Value>,
    },
    Ids(Vec<u32>),
    Compound(Vec<NodeSet>),
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "input_type")]
pub enum Input {
    #[serde(rename = "current_clamp")]
    CurrentClamp {
        module: String,
        #[serde(deserialize_with = "maybe_vec")]
        amp: Vec<f64>,
        #[serde(deserialize_with = "maybe_vec")]
        delay: Vec<f64>,
        #[serde(deserialize_with = "maybe_vec")]
        duration: Vec<f64>,
        node_set: Option<NodeSet>,
        #[serde(default = "yes")]
        enabled: bool,
    },
    #[serde(rename = "spikes")]
    Spikes {
        module: String,
        #[serde(deserialize_with = "maybe_vec")]
        input_file: Vec<String>,
        node_set: NodeSet,
    },
    #[serde(rename = "lfp")]
    LFP {
        node_set: NodeSet,
        module: String,
        positions_file: String,
        mesh_files_dir: String,
        resistance: f64,
        waveform: Waveform,
        /// Not documented for this input type, accepted anyway: it is the only
        /// config-side way to keep an untranslatable input in a file that is
        /// otherwise fine.
        #[serde(default = "yes")]
        enabled: bool,
    },
    #[serde(rename = "csv")]
    CSV {
        module: String,
        node_set: Option<NodeSet>,
        rates: Option<String>,
        file: Option<String>,
        #[serde(default = "yes")]
        enabled: bool,
    },
    #[serde(rename = "nwb")]
    NWB {
        module: String,
        node_set: NodeSet,
        file: String,
        sweep_id: u32,
        downsample: f64,
        #[serde(default = "yes")]
        enabled: bool,
    },
    #[serde(rename = "syn_activity")]
    SynActivity {
        module: String,
        precell_filter: Map<String, Value>,
        #[serde(deserialize_with = "maybe_vec")]
        timestamps: Vec<f64>,
        node_set: NodeSet,
        #[serde(default = "yes")]
        enabled: bool,
    },
    #[serde(rename = "movie")]
    Movie {
        module: String,
        #[serde(default = "yes")]
        enabled: bool,
    },
}

/// One entry of the config's `inputs` map: either an `input_type` cantata has fields
/// for, or a tag it has never read (W1.3).
///
/// The unknown case exists because a tag cantata does not know used to abort the parse of
/// the *whole* file, which cost a config its other inputs
/// (`bio_450cells_replay/config.w_extern.json` holds a perfectly translatable `spikes`
/// input next to its `replay_spikes`) — and the message was serde's
/// `unknown variant \`replay_spikes\`, expected one of ...`, advertising `csv`, `nwb`,
/// `lfp` and `movie` as if cantata translated them.
///
/// Serde cannot express this in one derive: `#[serde(other)]` is unit-only, so it would
/// discard the tag that the refusal has to print. The deserializer below therefore peeks
/// `input_type` and only then picks a path, which keeps the derived path for a *known*
/// tag — so a malformed known input still reports serde's own complaint about the field,
/// with the type named in front of it and the byte offset kept: reading a config from text
/// measured `an input of type "lfp": invalid type: string …, expected struct Waveform at
/// line 36 column 3`, where a peeked value alone would have no position to report.
#[derive(Debug)]
pub enum InputEntry {
    Known(Input),
    Unknown(OtherInput),
}

/// What cantata can still use from an input whose `input_type` it does not know.
///
/// `enabled` is the key that changes the answer: an untranslatable input the config has
/// switched off is skipped, not refused.
#[derive(Debug, Deserialize)]
pub struct OtherInput {
    /// The `input_type` as the config spells it.
    pub input_type: String,
    #[serde(default = "yes")]
    pub enabled: bool,
}

impl OtherInput {
    /// Why cantata cannot read this input, said in terms of what the tag means.
    ///
    /// Both spellings that occur upstream are bmtk's own and are in no spec, so a user
    /// cannot look them up; naming the reader each one selects is the useful half of the
    /// message. The tag itself is not repeated here — the refusal prints it.
    fn reason(&self) -> String {
        match self.input_type.as_str() {
            "allen" => "bmtk spells `nwb` this way: both select the same reader, which plays a \
                        current waveform recorded in an Allen ephys NWB sweep into the cell. A \
                        played waveform is not the step current cantata writes, and cantata \
                        reads neither"
                .to_owned(),
            "replay_spikes" => "replays a previous run's spike file through an edge population \
                                named inside the input, which cantata cannot translate because an \
                                input cannot contribute edges to the network"
                .to_owned(),
            _ => "cantata has no reader for this input_type".to_owned(),
        }
    }
}

/// The `input_type` tags [`Input`] has fields for. Beside the enum so it cannot drift:
/// a tag on this list is read by `Input`'s own derive.
const KNOWN_INPUT_TYPES: [&str; 7] = [
    "current_clamp",
    "spikes",
    "lfp",
    "csv",
    "nwb",
    "syn_activity",
    "movie",
];

impl<'de> Deserialize<'de> for InputEntry {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let entry = Value::deserialize(d)?;
        let tag = match entry.get("input_type") {
            Some(Value::String(tag)) => tag.clone(),
            Some(other) => {
                return Err(D::Error::custom(format!(
                    "an input's `input_type` must be a string, is {other}"
                )));
            }
            None => return Err(D::Error::custom("an input needs an `input_type`")),
        };
        if KNOWN_INPUT_TYPES.contains(&tag.as_str()) {
            // The map key is not visible to a value's deserializer, so this names the tag:
            // `an input of type "lfp"`, not `input "stim"`.
            return serde_json::from_value::<Input>(entry)
                .map_err(|e| D::Error::custom(format!("an input of type {tag:?}: {e}")))
                .map(InputEntry::Known);
        }
        let enabled = match entry.get("enabled") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(b)) => *b,
            Some(other) => {
                return Err(D::Error::custom(format!(
                    "an input of type {tag:?}: `enabled` must be true or false, is {other}"
                )));
            }
        };
        Ok(InputEntry::Unknown(OtherInput {
            input_type: tag,
            enabled,
        }))
    }
}

impl InputEntry {
    /// The `input_type` tag as the config spells it — for an unknown tag, the spelling
    /// the config used, not something cantata invented for it (W1.3).
    pub fn input_type(&self) -> &str {
        match self {
            InputEntry::Known(Input::CurrentClamp { .. }) => "current_clamp",
            InputEntry::Known(Input::Spikes { .. }) => "spikes",
            InputEntry::Known(Input::LFP { .. }) => "lfp",
            InputEntry::Known(Input::CSV { .. }) => "csv",
            InputEntry::Known(Input::NWB { .. }) => "nwb",
            InputEntry::Known(Input::SynActivity { .. }) => "syn_activity",
            InputEntry::Known(Input::Movie { .. }) => "movie",
            InputEntry::Unknown(other) => &other.input_type,
        }
    }

    /// `enabled`, which only `current_clamp` documents but every input accepts.
    pub fn is_enabled(&self) -> bool {
        match self {
            InputEntry::Known(input) => match input {
                Input::CurrentClamp { enabled, .. }
                | Input::LFP { enabled, .. }
                | Input::CSV { enabled, .. }
                | Input::NWB { enabled, .. }
                | Input::SynActivity { enabled, .. }
                | Input::Movie { enabled, .. } => *enabled,
                // A spike input with no file does nothing, and `spikes` is read on a
                // path of its own; there is no `enabled` to ask.
                Input::Spikes { .. } => true,
            },
            InputEntry::Unknown(other) => other.enabled,
        }
    }

    /// `Some(reason)` when nothing in the translation reads this input, `None`
    /// when it is one of [`TRANSLATED_INPUT_TYPES`] (W1.4). The reason for a tag
    /// cantata has never read comes from the config's own spelling (W1.3), which is
    /// why this is a `String` and not a `&'static str`.
    pub fn unsupported(&self) -> Option<String> {
        match self {
            InputEntry::Unknown(other) => Some(other.reason()),
            InputEntry::Known(Input::CurrentClamp { .. })
            | InputEntry::Known(Input::Spikes { .. }) => None,
            InputEntry::Known(Input::LFP { .. }) => Some(
                "extracellular stimulation needs a transfer resistance per target, which cantata \
                 does not compute"
                    .to_owned(),
            ),
            InputEntry::Known(Input::CSV { .. }) => Some(
                "rate-driven input has to become a spike generator, which cantata does not build \
                 (see W1.17)"
                    .to_owned(),
            ),
            InputEntry::Known(Input::NWB { .. }) => {
                Some("NWB sweep protocols are not read".to_owned())
            }
            InputEntry::Known(Input::SynActivity { .. }) => {
                Some("direct synaptic-activity input is not read".to_owned())
            }
            InputEntry::Known(Input::Movie { .. }) => {
                Some("image-driven input is not read".to_owned())
            }
        }
    }

    /// The input, when cantata knows how to read it. Every reader in the build goes
    /// through this, so an unknown tag cannot reach a translation by accident.
    pub fn input(&self) -> Option<&Input> {
        match self {
            InputEntry::Known(input) => Some(input),
            InputEntry::Unknown(_) => None,
        }
    }
}

/// The `input_type` values cantata can translate today (W1.4). Everything else
/// still *parses* — one unusable input must not void a file whose remaining
/// inputs are translatable — and is then refused by name rather than dropped.
pub const TRANSLATED_INPUT_TYPES: [&str; 2] = ["current_clamp", "spikes"];

/// Refuse every enabled input cantata cannot translate, naming each one, the
/// reason, and what *is* translated (W1.4, gate A2).
///
/// Before this, `csv`, `nwb`, `lfp`, `syn_activity` and `movie` parsed and were
/// then never looked at, so the run completed with a stimulus missing — a
/// plausible raster built from less input than the config asked for.
///
/// An unsupported input with `"enabled": false` is skipped with a note: that is
/// the config's own statement that the input is not part of this run, and the
/// alternative — refusing to read the file at all — would make an intentionally
/// disabled input indistinguishable from a forgotten one.
pub fn check_translatable(inputs: &Inputs) -> Result<()> {
    let mut refused = Vec::new();
    for (name, input) in inputs {
        let Some(reason) = input.unsupported() else {
            continue;
        };
        if input.is_enabled() {
            refused.push(format!(
                "  input {name:?} has input_type {:?}: {reason}",
                input.input_type()
            ));
        } else {
            eprintln!(
                "[NOTE] input {name:?} has input_type {:?}, which cantata cannot translate, but \
                 it is disabled: skipping.",
                input.input_type()
            );
        }
    }
    if !refused.is_empty() {
        bail!(
            "This config asks for input cantata cannot translate:\n{}\nTranslated input types \
             are {TRANSLATED_INPUT_TYPES:?}. Drop the input, or set \"enabled\": false on it to \
             say that it is deliberately not part of this run.",
            refused.join("\n")
        );
    }
    Ok(())
}

impl Input {
    fn resolve_manifest(&mut self, manifest: &Manifest, base: &Path) -> Result<()> {
        match self {
            Input::Spikes { input_file, .. } => input_file
                .iter_mut()
                .try_for_each(|i| resolve_manifest(i, manifest, base)),
            Input::NWB { file, .. } => resolve_manifest(file, manifest, base),
            Input::LFP {
                positions_file,
                mesh_files_dir,
                ..
            } => {
                resolve_manifest(positions_file, manifest, base)?;
                resolve_manifest(mesh_files_dir, manifest, base)
            }
            Input::CSV {
                file: Some(file), ..
            } => resolve_manifest(file, manifest, base),
            _ => Ok(()),
        }
    }
}

impl InputEntry {
    /// An input cantata cannot read has no paths to resolve, and none are invented for
    /// it: the config is refused before anything looks at them.
    fn resolve_manifest(&mut self, manifest: &Manifest, base: &Path) -> Result<()> {
        match self {
            InputEntry::Known(input) => input.resolve_manifest(manifest, base),
            InputEntry::Unknown(_) => Ok(()),
        }
    }
}

pub type Inputs = Map<String, InputEntry>;

/// Sort spikes by...
#[derive(Debug, Deserialize, Serialize, Default)]
pub enum SpikeSortOrder {
    /// ... unsorted, as from the source
    #[default]
    None,
    /// ... time of occurence
    #[serde(rename = "time")]
    Time,
    /// ... id of source
    #[serde(rename = "id")]
    Id,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Output {
    log_file: String,
    output_dir: String,
    spikes_file: Option<String>,
    spikes_file_csv: Option<String>,
    #[serde(default)]
    spikes_sort_order: SpikeSortOrder,
    #[serde(default = "no")]
    overwrite_output_dir: bool,
}

/// The set of nodes are represented by a vector of Nodes.
/// Each entry specifies a file for node types and node
/// instances where
#[derive(Debug, Deserialize, Serialize)]
pub struct Nodes {
    #[serde(rename = "nodes_file")]
    pub nodes: String,
    #[serde(rename = "node_types_file")]
    pub types: String,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Edges {
    #[serde(rename = "edges_file")]
    pub edges: String,
    #[serde(rename = "edge_types_file")]
    pub types: String,
}

impl Edges {
    fn resolve_manifest(&mut self, manifest: &Manifest, base: &Path) -> Result<()> {
        resolve_manifest(&mut self.edges, manifest, base)?;
        resolve_manifest(&mut self.types, manifest, base)
    }
}

impl Nodes {
    fn resolve_manifest(&mut self, manifest: &Manifest, base: &Path) -> Result<()> {
        resolve_manifest(&mut self.nodes, manifest, base)?;
        resolve_manifest(&mut self.types, manifest, base)
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Network {
    pub nodes: Vec<Nodes>,
    #[serde(default)]
    pub edges: Vec<Edges>,
}

impl Network {
    fn resolve_manifest(&mut self, manifest: &Manifest, base: &Path) -> Result<()> {
        self.nodes
            .iter_mut()
            .try_for_each(|n| n.resolve_manifest(manifest, base))?;
        self.edges
            .iter_mut()
            .try_for_each(|n| n.resolve_manifest(manifest, base))
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub struct NetworkFile {
    #[serde(default)]
    manifest: Manifest,
    #[serde(default)]
    components: Components,
    #[serde(alias = "networks")]
    pub network: Network,
}

#[derive(Debug, Deserialize, Serialize, Default)]
#[serde(untagged)]
pub enum NetworkOrFile {
    #[default]
    Empty,
    File(String),
    Inline(Network),
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Report {
    pub cells: NodeSet,
    pub variable_name: String,
    pub module: String,
    #[serde(default, deserialize_with = "maybe_vec")]
    pub sections: Vec<String>,
    pub start_time: Option<f64>,
    pub end_time: Option<f64>,
    pub dt: Option<f64>,
    pub unit: Option<String>,
    pub file_name: Option<String>,
    #[serde(default = "yes")]
    pub enabled: bool,
    // There's a metric ton of undocumented keys:
    // * electrode positions
    // * transform
    // * syn_types
    // ...
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SimulationRaw {
    #[serde(default)]
    manifest: Manifest,
    run: Run,
    target_simulator: String,
    #[serde(default)]
    conditions: Conditions,
    inputs: Inputs,
    output: Output,
    #[serde(alias = "networks", default)]
    network: NetworkOrFile,
    #[serde(default)]
    components: Components,
    #[serde(default)]
    reports: Map<String, Report>,
    #[serde(default)]
    node_sets: Map<String, NodeSet>,
    node_sets_file: Option<String>,
}

#[derive(Debug)]
pub struct Simulation {
    pub run: Run,
    pub target_simulator: String,
    pub conditions: Conditions,
    pub inputs: Inputs,
    pub output: Output,
    pub network: Network,
    pub components: Components,
    pub reports: Map<String, Report>,
    pub node_sets: Map<String, NodeSet>,
}

impl Simulation {
    pub fn from_file(path: &str) -> Result<Self> {
        let path = PathBuf::from_str(path)
            .map_err(anyhow::Error::from)
            .and_then(|p| p.canonicalize().map_err(anyhow::Error::from))
            .with_context(|| format!("Resolving simulation path {path:?}"))?;
        let base_dir = path
            .parent()
            .ok_or_else(|| anyhow!("Couldn't find parent of {path:?}."))?;
        let rd = std::io::BufReader::with_capacity(
            1024 * 1024,
            File::open(&path).with_context(|| format!("Opening {path:?}"))?,
        );

        // Read JSON
        let mut raw: SimulationRaw = serde_json::de::from_reader(rd)
            .with_context(|| format!("Parsing simulation {path:?}"))?;

        let base_dir_str = base_dir
            .to_str()
            .ok_or_else(|| anyhow!("Couldn't convert path '{base_dir:?}' to str"))?;
        raw.manifest.insert(
            "$configdir".to_string(),
            base_dir_str.to_string(),
        );
        raw.components
            .iter_mut()
            .try_for_each(|(_, it)| resolve_manifest(it, &raw.manifest, base_dir))?;
        raw.components
            .insert("base_dir".into(), base_dir_str.to_string());

        // Resolve the Network to an object
        let mut network = match raw.network {
            NetworkOrFile::Empty => return Err(anyhow!("No network defined!")),
            NetworkOrFile::File(file) => {
                let mut path = base_dir.join(file)
                    .to_str()
                    .ok_or_else(|| anyhow!("Couldn't convert path '{base_dir:?}' to str"))?
                    .to_string();
                resolve_manifest(&mut path, &raw.manifest, base_dir)?;
                let rd = std::io::BufReader::with_capacity(
                    1024 * 1024,
                    File::open(&path).with_context(|| format!("Opening {path:?}"))?,
                );
                let mut net: NetworkFile = serde_json::de::from_reader(rd)
                    .with_context(|| format!("Parsing network {path:?}"))?;
                net.manifest.insert(
                    "$configdir".to_string(),
                    base_dir_str.to_string()
                );
                net.components
                    .iter_mut()
                    .try_for_each(|(_, it)| resolve_manifest(it, &net.manifest, base_dir))?;
                raw.components.append(&mut net.components);
                net.network.resolve_manifest(&net.manifest, base_dir)?;
                net.network
            }
            NetworkOrFile::Inline(net) => net,
        };
        network.resolve_manifest(&raw.manifest, base_dir)?;

        // Resolve the NodeSets
        let node_sets = {
            if let Some(file) = raw.node_sets_file {
                let mut path = base_dir.join(file)
                    .to_str()
                    .ok_or_else(|| anyhow!("Couldn't convert path '{base_dir:?}' to str"))?
                    .to_string();
                resolve_manifest(&mut path, &raw.manifest, base_dir)?;
                let rd = std::io::BufReader::with_capacity(
                    1024 * 1024,
                    File::open(&path).with_context(|| format!("Opening {path:?}"))?,
                );
                let nds: Map<String, NodeSet> = serde_json::de::from_reader(rd)
                    .with_context(|| format!("Parsing nodesets {path:?}"))?;
                raw.node_sets.extend(nds);
            }
            raw.node_sets
        };

        raw.inputs
            .values_mut()
            .try_for_each(|i| i.resolve_manifest(&raw.manifest, base_dir))?;

        // W1.4: refuse input cantata cannot translate, here rather than in the
        // build, so that every reader of a config — `build` and `spikes` alike —
        // gives the same answer.
        check_translatable(&raw.inputs).with_context(|| format!("Checking inputs of {path:?}"))?;

        Ok(Simulation {
            run: raw.run,
            target_simulator: raw.target_simulator,
            conditions: raw.conditions,
            inputs: raw.inputs,
            output: raw.output,
            network,
            components: raw.components,
            reports: raw.reports,
            node_sets,
        })
    }
}

#[cfg(test)]
mod tests {
    //! ALPHA-DESIGN.md §5.2 (config schema) and the W1.4 input policy.
    //!
    //! W1.4 is the policy half: `csv`, `nwb`, `lfp`, `syn_activity` and `movie`
    //! parsed fine and were then never read, so a build silently produced a raster
    //! from less stimulus than the config asked for (§5.2 gate A2). W1.3 is the
    //! parsing half underneath it: a tag cantata has never read used to abort the
    //! parse of the whole file, so these tests also pin that the file survives and the
    //! tag reaches the refusal as the config spelled it. The id of each test is the id
    //! of the work item it guards. Like the §5.1 tests, these build their config
    //! fragments as JSON rather than as Rust values, so they exercise the wire format.

    use super::*;
    use serde_json::json;

    /// A `current_clamp` input as a config spells it.
    fn current_clamp() -> Value {
        json!({"input_type": "current_clamp", "module": "linear", "amp": [0.1], "delay": [0.0],
               "duration": [100.0], "node_set": "cells"})
    }

    /// A `spikes` input as a config spells it.
    fn spikes() -> Value {
        json!({"input_type": "spikes", "module": "sonata", "input_file": "s.h5",
               "node_set": "cells"})
    }

    /// One input of each type cantata parses but cannot translate, with the tag a
    /// config has to use for it.
    fn untranslatable_cases() -> Vec<(&'static str, Value)> {
        vec![
            (
                "csv",
                json!({"input_type": "csv", "module": "builtin", "rates": "rates.h5",
                           "node_set": "cells"}),
            ),
            (
                "nwb",
                json!({"input_type": "nwb", "module": "pynwb", "node_set": "cells",
                           "file": "a.nwb", "sweep_id": 1, "downsample": 1.0}),
            ),
            (
                "lfp",
                json!({"input_type": "lfp", "node_set": "cells", "module": "osc",
                           "positions_file": "p.h5", "mesh_files_dir": "meshes",
                           "resistance": 1.0,
                           "waveform": {"shape": "sine", "del": 0.0, "amp": 1.0, "dur": 10.0,
                                        "freq": 1.0}}),
            ),
            (
                "syn_activity",
                json!({"input_type": "syn_activity", "module": "m",
                                    "precell_filter": {}, "timestamps": [1.0],
                                    "node_set": "cells"}),
            ),
            (
                "movie",
                json!({"input_type": "movie", "module": "multiscale"}),
            ),
        ]
    }

    /// Parse a whole `inputs` object, so the tests go through the wire format.
    fn inputs(entries: &[(&str, Value)]) -> Inputs {
        let mut obj = serde_json::Map::<String, Value>::new();
        for (name, body) in entries {
            obj.insert((*name).to_string(), (*body).clone());
        }
        serde_json::from_value::<Inputs>(Value::Object(obj))
            .expect("an untranslatable input must still parse.")
    }

    /// W1.4: every input type cantata cannot translate is refused, named, and the
    /// error says which types *are* translated.
    ///
    /// The name matters as much as the refusal: a config holds several inputs, and
    /// "unsupported input type" without one sends the user hunting through the file.
    #[test]
    fn w1_4_untranslatable_inputs_are_refused_by_name() {
        for (tag, body) in untranslatable_cases() {
            let inputs = inputs(&[("a_clamp", current_clamp()), ("offender", body)]);
            let err = check_translatable(&inputs)
                .expect_err(&format!("{tag} must not be accepted silently"));
            let msg = err.to_string();
            assert!(
                msg.contains("offender"),
                "{tag}: must name the input: {msg}"
            );
            assert!(msg.contains(tag), "{tag}: must name the input_type: {msg}");
            for ok in TRANSLATED_INPUT_TYPES {
                assert!(
                    msg.contains(ok),
                    "{tag}: must list {ok} as translated: {msg}"
                );
            }
            assert!(
                msg.contains("enabled"),
                "{tag}: the refusal must give the way out: {msg}"
            );
        }
    }

    /// W1.4: what cantata does translate is accepted, and the check is silent.
    #[test]
    fn w1_4_translatable_inputs_are_accepted() {
        let inputs = inputs(&[("clamp", current_clamp()), ("driver", spikes())]);
        check_translatable(&inputs).expect("current_clamp and spikes are translated");
    }

    /// W1.4: `enabled: false` is the config's own way to keep an untranslatable
    /// input in a file that is otherwise fine.
    #[test]
    fn w1_4_disabled_untranslatable_input_is_skipped() {
        for (tag, mut body) in untranslatable_cases() {
            body.as_object_mut()
                .unwrap()
                .insert("enabled".into(), json!(false));
            let inputs = inputs(&[("offender", body)]);
            check_translatable(&inputs)
                .unwrap_or_else(|e| panic!("{tag} with enabled=false must be skipped, got {e}"));
        }
    }

    /// W1.4: an absent `enabled` means the input is part of the run.
    ///
    /// This default is what keeps the escape hatch from becoming the silent failure
    /// it replaces: were `enabled` to default to false, a typo in the key would drop
    /// the stimulus without a word, which is the original defect.
    #[test]
    fn w1_4_absent_enabled_means_enabled() {
        for (tag, body) in untranslatable_cases() {
            assert!(
                !body.as_object().unwrap().contains_key("enabled"),
                "{tag}: the fixture must omit enabled"
            );
            let inputs = inputs(&[("offender", body)]);
            for input in inputs.values() {
                assert!(input.is_enabled(), "{tag} must default to enabled");
            }
            assert!(
                check_translatable(&inputs).is_err(),
                "{tag} without an enabled key must be refused, not skipped"
            );
        }
        assert!(
            inputs(&[("clamp", current_clamp())])["clamp"].is_enabled(),
            "a translated input defaults to enabled as well"
        );
    }

    /// W1.4 (schema): the tag of every variant is the string a config spells,
    /// including where the Rust name differs from it.
    ///
    /// `Movie`/`movie` and `SynActivity`/`syn_activity` are the two that fail
    /// silently if a `serde(rename)` is dropped: the variant still compiles, and the
    /// config simply stops parsing.
    ///
    /// The `Known` assert is W1.3's guard on `KNOWN_INPUT_TYPES`: a tag dropped from that
    /// list would still report its own spelling through `Unknown`, so the tag check alone
    /// cannot see the drift — only the variant it lands in can.
    #[test]
    fn w1_4_the_tag_of_every_variant_is_what_the_config_spells() {
        let mut cases = untranslatable_cases();
        cases.push(("current_clamp", current_clamp()));
        cases.push(("spikes", spikes()));
        for (tag, body) in cases {
            let inputs = inputs(&[("x", body)]);
            assert_eq!(
                inputs["x"].input_type(),
                tag,
                "the input_type tag of {tag} drifted"
            );
            assert!(
                matches!(inputs["x"], InputEntry::Known(_)),
                "{tag}: a tag `Input` has fields for must not read as Unknown — add it to \
                 KNOWN_INPUT_TYPES"
            );
        }
    }

    /// The two `input_type` values the upstream examples use that no spec names, copied
    /// as their configs spell them — bmtk's `bio_all_active_sweep` and
    /// `bio_450cells_replay` respectively.
    fn unknown_cases() -> Vec<(&'static str, Value)> {
        vec![
            (
                "allen",
                json!({"module": "IClamp", "input_type": "allen", "node_set": "all",
                       "file": "${INPUT_DIR}/488683423_ephys.nwb", "sweep_id": 35}),
            ),
            (
                "replay_spikes",
                json!({"input_type": "replay_spikes", "module": "replay",
                       "spikes_file": "$PREV_RESULTS_DIR/spikes.h5",
                       "source_node_set": {"population": "internal",
                                           "model_name": ["Rorb", "Scnn1a", "Nr5a1"]},
                       "target_node_set": {"population": "internal", "model_name": "Scnn1a",
                                           "model_type": "biophysical"},
                       "edges": {"edges_file": "$NETWORK_DIR/internal_internal_edges.h5",
                                 "edge_types_file":
                                     "$NETWORK_DIR/internal_internal_edge_types.csv"}}),
            ),
        ]
    }

    /// W1.3: an `input_type` cantata has never read must not void the file it sits in.
    ///
    /// The corpus case that matters is `bio_450cells_replay/config.w_extern.json`, which
    /// pairs a `replay_spikes` with a translatable sonata `spikes` input: the unknown tag
    /// aborted the whole parse, so the readable input was never even looked at.
    #[test]
    fn w1_3_an_unknown_input_type_does_not_void_the_file() {
        for (tag, body) in unknown_cases() {
            let inputs = inputs(&[("clamp", current_clamp()), ("offender", body)]);
            assert!(
                matches!(
                    inputs["clamp"],
                    InputEntry::Known(Input::CurrentClamp { .. })
                ),
                "{tag}: the translatable input in the same file must survive: {:?}",
                inputs["clamp"]
            );
            match &inputs["offender"] {
                InputEntry::Unknown(other) => assert_eq!(
                    other.input_type, tag,
                    "the config's own spelling must be kept, not invented over"
                ),
                other => panic!("{tag}: must parse as Unknown, got {other:?}"),
            }
            assert_eq!(inputs["offender"].input_type(), tag);
            assert!(
                inputs["offender"].input().is_none(),
                "{tag}: an input cantata cannot read must not reach a translation"
            );
        }
    }

    /// W1.3: the refusal says what the tag *means*, because neither spelling is in the
    /// SONATA spec or in pySONATA — a user cannot look one up.
    #[test]
    fn w1_3_unknown_tags_are_refused_with_what_they_mean() {
        for (tag, body) in unknown_cases() {
            let meaning = match tag {
                "allen" => "bmtk spells `nwb`",
                "replay_spikes" => "edge population",
                other => other,
            };
            let err = check_translatable(&inputs(&[("offender", body)]))
                .expect_err(&format!("{tag} must not be accepted silently"));
            let msg = err.to_string();
            for needle in ["offender", tag, meaning, "enabled"] {
                assert!(
                    msg.contains(needle),
                    "{tag}: the refusal must contain {needle:?}: {msg}"
                );
            }
            for ok in TRANSLATED_INPUT_TYPES {
                assert!(
                    msg.contains(ok),
                    "{tag}: must list {ok} as translated: {msg}"
                );
            }
        }
    }

    /// W1.3: `enabled: false` is the way out for an unknown tag too. Without it the
    /// escape hatch W1.4 offers would be unreachable for exactly the configs W1.3 fixes,
    /// because they could not be parsed to have it read.
    #[test]
    fn w1_3_disabled_unknown_input_is_skipped() {
        for (tag, mut body) in unknown_cases() {
            body.as_object_mut()
                .unwrap()
                .insert("enabled".into(), json!(false));
            check_translatable(&inputs(&[("offender", body)])).unwrap_or_else(|e| {
                panic!("{tag} with enabled=false must be skipped, got {e}");
            });
        }
    }

    /// W1.3 (the trade pinned): a *known* tag is still read by `Input`'s derive, so a
    /// malformed field keeps serde's own complaint about that field — and when the config
    /// is read from text, its byte offset too, which a peeked value alone could not give.
    ///
    /// This is the shape `bio_comsol/config_comsol_1c.json` hits in the corpus.
    #[test]
    fn w1_3_a_malformed_known_input_still_names_its_field() {
        let text = r#"{"stim": {"input_type": "lfp", "module": "osc", "node_set": "cells",
                               "positions_file": "p.h5", "mesh_files_dir": "meshes",
                               "resistance": 1.0,
                               "waveform": "$STIM_DIR/waveform.csv"}}"#;
        let err = serde_json::from_str::<Inputs>(text)
            .expect_err("a waveform spelled as a string must not parse")
            .to_string();
        assert!(
            err.contains("an input of type \"lfp\""),
            "the complaint must say which input type was being read: {err}"
        );
        assert!(
            err.contains("expected struct Waveform"),
            "the complaint must keep serde's word about the field: {err}"
        );
        assert!(
            err.contains("at line"),
            "the complaint must keep the position, which is why a known tag is still read \
             by the derive: {err}"
        );
    }

    /// W1.3: an entry that does not name a tag at all is an error, not a silently
    /// unknown input — there would be nothing to refuse by name.
    #[test]
    fn w1_3_an_input_without_a_string_input_type_is_an_error() {
        for (body, needle) in [
            (
                json!({"module": "IClamp"}),
                "an input needs an `input_type`",
            ),
            (
                json!({"input_type": 3, "module": "IClamp"}),
                "must be a string",
            ),
        ] {
            let err = serde_json::from_value::<Inputs>(json!({"stim": body}))
                .expect_err("an untagged input must not parse")
                .to_string();
            assert!(err.contains(needle), "{needle} is missing from: {err}");
        }
    }
}
