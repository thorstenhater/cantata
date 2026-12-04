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

/// The `input_type` values cantata can translate today (W1.4). Everything else
/// still *parses* — one unusable input must not void a file whose remaining
/// inputs are translatable — and is then refused by name rather than dropped.
pub const TRANSLATED_INPUT_TYPES: [&str; 2] = ["current_clamp", "spikes"];

impl Input {
    /// The `input_type` tag as the config spells it.
    pub fn input_type(&self) -> &'static str {
        match self {
            Input::CurrentClamp { .. } => "current_clamp",
            Input::Spikes { .. } => "spikes",
            Input::LFP { .. } => "lfp",
            Input::CSV { .. } => "csv",
            Input::NWB { .. } => "nwb",
            Input::SynActivity { .. } => "syn_activity",
            Input::Movie { .. } => "movie",
        }
    }

    /// `enabled`, which only `current_clamp` documents but every input accepts.
    pub fn is_enabled(&self) -> bool {
        match self {
            Input::CurrentClamp { enabled, .. }
            | Input::LFP { enabled, .. }
            | Input::CSV { enabled, .. }
            | Input::NWB { enabled, .. }
            | Input::SynActivity { enabled, .. }
            | Input::Movie { enabled, .. } => *enabled,
            // A spike input with no file does nothing, and `spikes` is read on a
            // path of its own; there is no `enabled` to ask.
            Input::Spikes { .. } => true,
        }
    }

    /// `Some(reason)` when nothing in the translation reads this input, `None`
    /// when it is one of [`TRANSLATED_INPUT_TYPES`] (W1.4).
    pub fn unsupported(&self) -> Option<&'static str> {
        match self {
            Input::CurrentClamp { .. } | Input::Spikes { .. } => None,
            Input::LFP { .. } => Some(
                "extracellular stimulation needs a transfer resistance per target, which cantata \
                 does not compute",
            ),
            Input::CSV { .. } => Some(
                "rate-driven input has to become a spike generator, which cantata does not build \
                 (see W1.17)",
            ),
            Input::NWB { .. } => Some("NWB sweep protocols are not read"),
            Input::SynActivity { .. } => Some("direct synaptic-activity input is not read"),
            Input::Movie { .. } => Some("image-driven input is not read"),
        }
    }
}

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

pub type Inputs = Map<String, Input>;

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

#[derive(Debug, Deserialize, Serialize)]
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

        raw.manifest.insert(
            "$configdir".to_string(),
            base_dir
                .to_str()
                .expect("Couldn't convert path to str")
                .into(),
        );
        raw.components
            .iter_mut()
            .try_for_each(|(_, it)| resolve_manifest(it, &raw.manifest, base_dir))?;
        raw.components
            .insert("base_dir".into(), base_dir.to_str().unwrap().into());

        // Resolve the Network to an object
        let mut network = match raw.network {
            NetworkOrFile::Empty => return Err(anyhow!("No network defined!")),
            NetworkOrFile::File(file) => {
                let mut path: String = base_dir.join(file).to_str().unwrap().into();
                resolve_manifest(&mut path, &raw.manifest, base_dir)?;
                let rd = std::io::BufReader::with_capacity(
                    1024 * 1024,
                    File::open(&path).with_context(|| format!("Opening {path:?}"))?,
                );
                let mut net: NetworkFile = serde_json::de::from_reader(rd)
                    .with_context(|| format!("Parsing network {path:?}"))?;
                net.manifest.insert(
                    "$configdir".to_string(),
                    base_dir
                        .to_str()
                        .expect("Couldn't convert path to str")
                        .into(),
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
                let mut path: String = base_dir.join(file).to_str().unwrap().into();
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
    //! from less stimulus than the config asked for (§5.2 gate A2). The id of each
    //! test is the id of the work item it guards. Like the §5.1 tests, these build
    //! their config fragments as JSON rather than as Rust values, so they exercise
    //! the wire format.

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
            .expect("an untranslatable input must still parse; failing to parse is W1.3, not W1.4")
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
        }
    }
}
