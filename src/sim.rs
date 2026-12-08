use crate::{
    Map,
    err::{Context, Result},
    fit::Attribute,
    r#gen::{KIND_CABLE, KIND_LIF, KIND_SOURCE},
    raw,
    sup::*,
};
use anyhow::{anyhow, bail};
use hdf5_metno as hdf5;
use serde::{Deserialize, Serialize};
use std::{fs::File, path::Path, str::FromStr};
use tracing::{Level, event, span, warn};

/// Model types currently known to SONATA
///
/// * single_compartment
///
///   A single cylindrical compartment is created with length equal to diameter,
///   thus the same effective area as that of a sphere of the same diameter. The
///   diameter is defined by an additional expected dynamics_param `D`, which
///   defaults to 1 um. Further, the passive mechanism is inserted and the
///   additional mechanisms named in the `model_template` required attribute.
///
/// * point_neuron
///
///   The actual model type is defined by the `model_template` required
///   attribute, eg an NMODL file for NRN and for NEST/PyNN, model_template will
///   provide the name of a built-in model.
///
/// * virtual
///
///   Placeholder neuron, which is not otherwise simulated, but can a the source
///   of spikes.
///
/// * biophysical
///
///   A compartmental neuron. The attribute morphology must be defined, either
///   via the node or node_type.
///
///  In addition, any number of Key:Value pairs may be listed
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(tag = "model_type")]
pub enum ModelType {
    #[serde(rename = "biophysical")]
    Biophysical {
        model_template: String,
        #[serde(flatten)]
        attributes: Map<Box<str>, Attribute>,
    },
    #[serde(rename = "single_compartment")]
    Single {
        model_template: String,
        #[serde(flatten)]
        attributes: Map<Box<str>, Attribute>,
    },
    #[serde(rename = "point_neuron")]
    #[serde(alias = "point_process")] // NOTE _is_ this the same?
    Point {
        model_template: String,
        #[serde(flatten)]
        attributes: Map<Box<str>, Attribute>,
    },
    #[serde(rename = "virtual")]
    Virtual {
        #[serde(flatten)]
        attributes: Map<Box<str>, Attribute>,
    },
}

/// The `model_type` values cantata can build a cell from (W1.5). A value the
/// parser does not know — `population` (BMTK's rate-based cells) is the corpus
/// case — is refused by the type-table reader, which names the row and lists
/// these.
pub const TRANSLATED_MODEL_TYPES: [&str; 3] = ["biophysical", "point_neuron", "virtual"];

impl ModelType {
    /// The `model_type` tag as `node_types.csv` spells it.
    pub fn tag(&self) -> &'static str {
        match self {
            ModelType::Biophysical { .. } => "biophysical",
            ModelType::Single { .. } => "single_compartment",
            ModelType::Point { .. } => "point_neuron",
            ModelType::Virtual { .. } => "virtual",
        }
    }

    /// The cell kind cantata writes for this type, or the reason it cannot
    /// (W1.5).
    ///
    /// `single_compartment` was a `todo!()`, so one such row panicked the build
    /// of an otherwise translatable network. It stays an error — §5.10 puts it
    /// outside the alpha — but now says what is missing.
    pub fn cell_kind(&self) -> Result<u32> {
        match self {
            ModelType::Biophysical { .. } => Ok(KIND_CABLE),
            ModelType::Point { .. } => Ok(KIND_LIF),
            ModelType::Virtual { .. } => Ok(KIND_SOURCE),
            ModelType::Single { .. } => bail!(
                "model_type {:?} is not translated; translated model types are \
                 {TRANSLATED_MODEL_TYPES:?}. A single-compartment cell is neither a cable cell \
                 (there is no morphology to compile) nor a LIF cell (its SONATA dynamics are \
                 conductance-based, not leak parameters), so cantata has nothing to build it from.",
                self.tag()
            ),
        }
    }
}

/// Types are defined in CSV files with one named column for each attribute.
/// Separator is a single space.
/// Non scalar attributes may be given provided values are quoted and their
/// components are separated by spaces.
/// Node type columns will be assigned to node attributes indexed by the type id.
/// Columns are:
/// - node_type_id: required; defines the node_type_id of this row.
/// - population: required in either this, or the nodes.h5; defines the population.
///   Multiple populations may define the same node_type_id.
/// - model_type: required, and may be defined only in the node_types.csv
/// - required columns may also appear in the instance H5; defined by the population
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct NodeType {
    /// unique -- within population -- id of this type. Used in instances to
    /// reference this type.
    #[serde(rename = "node_type_id")]
    pub type_id: u32,
    /// population using this type. Might be given by instance file, this, or
    /// both
    #[serde(rename = "pop_name")]
    pub population: Option<String>,
    /// holds the actual parameter data
    #[serde(flatten)]
    pub model_type: ModelType,
    /// type-wide dynamics, pulled from the model-type
    #[serde(default)]
    pub dynamics: Map<Box<str>, f64>,
}

/// A type-table column value that means "no value" (W1.6).
///
/// Allen's `*_node_types.csv` files carry these as literal strings and several
/// spellings are in circulation: `NULL` and `NONE` both appear in
/// `cortex_node_types.csv`. Only the literal `NULL` was dropped, so `NONE` went
/// on to become a resource lookup — `Couldn't find required resource NONE` —
/// which reads as a missing file rather than as an empty column.
fn is_sentinel(value: &Attribute) -> bool {
    matches!(
        value,
        Attribute::String(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "" | "null" | "none")
    )
}

/// Drop every sentinel of one row's attributes and count the columns that
/// carried one (W1.6).
fn drop_sentinels(attributes: &mut Map<Box<str>, Attribute>, dropped: &mut Map<Box<str>, usize>) {
    let hit = attributes
        .iter()
        .filter(|(_, v)| is_sentinel(v))
        .map(|(k, _)| k.clone())
        .collect::<Vec<_>>();
    for column in &hit {
        *dropped.entry(column.clone()).or_insert(0) += 1;
    }
    attributes.retain(|k, _| !hit.contains(k));
}

/// Report a table's sentinels once per column (W1.6).
///
/// Once per column, not once per row: a sentinel is a property of the column,
/// and 500 identical warnings teach nothing about the 501st row.
fn report_sentinels(dropped: &Map<Box<str>, usize>, table: &str, path: &Path) {
    for (column, rows) in dropped {
        warn!(
            "[NOTE] {table} {}: dropped {rows} sentinel value(s) (one of NULL, NONE, null, none, \
             empty) from column {column}",
            path.display(),
        );
    }
}

/// Read one of the space-separated type tables (`node_types.csv`,
/// `edge_types.csv`).
///
/// A row that will not deserialize names the file and which data row it is
/// (W1.5). The old code collected the whole table into one `Result`, so
/// `unknown variant population, expected one of …` arrived without a row number
/// and read as "this file is broken" instead of "row 7 of it".
fn read_type_table<T: serde::de::DeserializeOwned, R: std::io::Read>(
    rd: R,
    path: &Path,
) -> Result<Vec<T>> {
    let mut rdr = csv::ReaderBuilder::new().delimiter(b' ').from_reader(rd);
    let mut rows = Vec::new();
    for (n, row) in rdr.deserialize().enumerate() {
        match row {
            Ok(row) => rows.push(row),
            Err(e) => bail!(
                "Cannot read data row {} of {} (the header is the line before it): {e}",
                n + 1,
                path.display()
            ),
        }
    }
    Ok(rows)
}

impl NodeType {
    /// Drop the sentinel values of this row's attributes, counting the columns
    /// they appeared in (W1.6).
    fn clean_up(&mut self, dropped: &mut Map<Box<str>, usize>) {
        match &mut self.model_type {
            ModelType::Biophysical { attributes, .. }
            | ModelType::Single { attributes, .. }
            | ModelType::Point { attributes, .. }
            | ModelType::Virtual { attributes } => {
                drop_sentinels(attributes, dropped);
            }
        }
    }

    pub fn attributes(&self) -> &Map<Box<str>, Attribute> {
        match &self.model_type {
            ModelType::Biophysical { attributes, .. }
            | ModelType::Single { attributes, .. }
            | ModelType::Point { attributes, .. }
            | ModelType::Virtual { attributes } => attributes,
        }
    }
}

#[derive(Debug)]
pub struct ParameterGroup {
    pub id: u32,
    pub dynamics: Map<Box<str>, Vec<f64>>,
    pub custom: Map<Box<str>, Vec<f64>>,
}

/// Populations are stored HDF5 files, and have an associated node types file to
/// define node_type_ids and assign attributes common across a population.
/// NOTE: node_types file may be shared by multiple population files.
///
/// Node groups are represented as HDF5 groups (with population as parent)
/// containing a dataset for each parameter of length equal to the number of
/// nodes in the group.
///
/// If an attribute is defined in both the node types and the node instances, the
/// latter overrides the former.
///
/// We have the following layout for the node instance HDF5 file:
///
/// Path                                 Type                      Required
/// =================================    ======================    ============
/// /nodes                               Group
///     * /<population_name>             Group
///         * /node_type_id              Dataset{N_total_nodes}    X
///         * /node_id                   Dataset{N_total_nodes}    X
///         * /node_group_id             Dataset{N_total_nodes}    X
///         * /node_group_index          Dataset{N_total_nodes}    X
///         * /<group_id>                Group                     one per unique group_id, at least one
///             * /dynamics_params       Group                     X (may be empty, though)
///                 * /<param>           Dataset {M_nodes}
///             * /<custom_attribute>    Dataset {M_nodes}
///
/// Notes:
/// * For each unique entry in node_group_id we expect one <group_id> group
///   under the population
#[derive(Debug)]
pub struct NodePopulation {
    pub name: Box<str>,
    pub size: usize,
    pub type_ids: Vec<u32>,
    pub node_ids: Vec<u32>,
    pub group_ids: Vec<u32>,
    pub group_indices: Vec<u32>,
    pub groups: Vec<ParameterGroup>,
}

#[derive(Debug)]
pub struct NodeList {
    pub types: Vec<NodeType>,
    pub populations: Vec<NodePopulation>,
}

impl NodeList {
    fn new(nodes: &raw::Nodes) -> Result<Self> {
        let path = &nodes.types;
        let path = std::path::PathBuf::from_str(&nodes.types)
            .map_err(anyhow::Error::from)
            .and_then(|p| p.canonicalize().map_err(anyhow::Error::from))
            .with_context(|| format!("Resolving node types {path}"))?;
        let rd = std::io::BufReader::with_capacity(
            1024 * 1024,
            File::open(&path).with_context(|| format!("Opening {path:?}"))?,
        );
        let mut tys = read_type_table::<NodeType, _>(rd, &path)
            .with_context(|| format!("Parsing node types {path:?}"))?;
        let mut dropped = Map::new();
        tys.iter_mut().for_each(|ty| ty.clean_up(&mut dropped));
        report_sentinels(&dropped, "node types", &path);
        let path = &nodes.nodes;
        let path = std::path::PathBuf::from_str(&nodes.nodes)
            .map_err(anyhow::Error::from)
            .and_then(|p| p.canonicalize().map_err(anyhow::Error::from))
            .with_context(|| format!("Resolving node instances {path}"))?;
        let node_instance_file = hdf5::file::File::open(&path)?;
        let nodes = node_instance_file.group("nodes")?;
        let populations = nodes
            .groups()
            .with_context(|| "Opening population list".to_string())?;

        let mut pops = Vec::new();
        for population in &populations {
            let name = ds_suffix(population)?;
            let size = population.dataset("node_type_id")?.size();
            let type_ids = get_int_dataset::<u32>(population, "node_type_id", size)?;
            let node_ids = if let Ok(ds) = population.dataset("node_id") {
                get_int_array::<u32>(&ds, size).with_context(|| {
                    format!("Reading node ids of node population data {name} of size {size}")
                })?
            } else {
                warn!("Node ids of population {name} could not read, using defaults 0..n-1");
                (0..size as u32).collect()
            };
            let group_ids = get_int_dataset::<u32>(population, "node_group_id", size)
                .with_context(|| {
                    format!("Reading group ids of node population data {name} of size {size}")
                })?;
            let group_indices = get_int_dataset::<u32>(population, "node_group_index", size)
                .with_context(|| {
                    format!("Reading group indices of node population data {name} of size {size}")
                })?;
            let mut groups = Vec::new();
            // NOTE We assume here that group ids are contiguous; yet, that is
            // said nowhere.
            let mut group_id = 0;
            loop {
                if let Ok(group) = population.group(&format!("{group_id}")) {
                    let mut dynamics = Map::new();
                    let mut custom = Map::new();
                    if let Ok(dynamics_params) = group.group("dynamics_params") {
                        for param in dynamics_params.datasets()?.iter() {
                            let values = get_float_array_unsized::<f64>(param)?.1;
                            let name: Box<str> = ds_suffix(param)?.into();
                            dynamics.insert(name, values);
                        }
                    }
                    for param in group.datasets()?.iter() {
                        let values = get_float_array_unsized::<f64>(param)?.1;
                        let name: Box<str> = ds_suffix(param)?.into();
                        custom.insert(name, values);
                    }

                    groups.push(ParameterGroup {
                        id: group_id as u32,
                        dynamics,
                        custom,
                    });
                } else {
                    break;
                }
                group_id += 1;
            }
            pops.push(NodePopulation {
                name: name.into(),
                size,
                type_ids,
                node_ids,
                group_ids,
                group_indices,
                groups,
            })
        }
        Ok(Self {
            types: tys,
            populations: pops,
        })
    }
}

/// types are defined in a CSV file of named columns; separator is a single space.
/// - edge_type_id; required
/// - population; required either in CSV or H5; handles populations defining the same edge_type_id
/// - any number of additional columns may freely be added.
#[derive(Debug, Serialize, Deserialize, Clone)]
struct EdgeType {
    #[serde(rename = "edge_type_id")]
    pub type_id: u32,
    #[serde(rename = "pop_name")]
    pub population: Option<String>,
    #[serde(flatten)]
    pub attributes: Map<Box<str>, Attribute>,
    #[serde(default)]
    pub dynamics: Map<Box<str>, f64>,
}

impl EdgeType {
    /// Drop this row's sentinel attributes, counting columns (W1.6).
    fn clean_up(&mut self, dropped: &mut Map<Box<str>, usize>) {
        drop_sentinels(&mut self.attributes, dropped);
    }
}

/// Parameters of an EdgeGroup
#[derive(Debug)]
struct EdgeGroup {
    pub id: u32,
    // afferent position in 3d
    pub x: Option<Vec<f32>>,
    pub y: Option<Vec<f32>>,
    pub z: Option<Vec<f32>>,
    // synaptic weight
    pub weight: Option<Vec<f32>>,
    pub delay: Option<Vec<f32>>,
    // custom dynamics
    pub dynamics: Map<Box<str>, Vec<f64>>,
}

/// Populations are stored HDF5 files, and have an associated edge types file to
/// define edge_type_ids and assign attributes common across a population.
/// NOTE: edge_types file may be shared by multiple population files.
///
/// Edge groups are represented as HDF5 groups (with population as parent)
/// containing a dataset for each parameter of length equal to the number of
/// edges in the group.
///
/// Edge populations are defined as groups and stored as sparse table via the
/// `source_node_id` and `target_node_id` datasets. These datasets have an
/// associated attribute "node_population" that specifies the node population
/// for resolving the node_ids of the source or target.
///
/// If an attribute is defined in both the edge types and the edge instances, the
/// latter overrides the former.
///
/// We have the following layout for the edge instance HDF5 file:
///
/// Path                                 Type                      Required
/// =================================    ======================    ============
/// /edges                               Group
///     * /<population_name>             Group
///         * /edge_type_id              Dataset{N_total_edges}    X
///         * /edge_id                   Dataset{N_total_edges}    X
///         * /edge_group_id             Dataset{N_total_edges}    X
///         * /edge_group_index          Dataset{N_total_edges}    X
///         * /source_node_id            Dataset{N_total_edges}    X
///             * /population_name       Attribute                 X
///         * /target_node_id            Dataset{N_total_edges}    X
///             * /population_name       Attribute                 X
///         * /<group_id>                Group
///             * /dynamics_params       Group
///                 * /<param>           Dataset {M_edges}
///             * /<custom_attribute>    Dataset {M_edges}
///
/// Notes:
/// * For each unique entry in edge_group_id we expect one <group_id> group
///   under the population
#[derive(Debug)]
struct EdgePopulation {
    size: usize,
    name: String,
    source_pop: String,
    target_pop: String,
    type_ids: Vec<u32>,
    group_ids: Vec<u32>,
    source_ids: Vec<u32>,
    target_ids: Vec<u32>,
    group_indices: Vec<u32>,
    groups: Vec<EdgeGroup>,
}

fn read_string_attr(attr: &hdf5::Attribute) -> Result<String> {
    let dtype = attr.dtype()?.to_descriptor()?;
    match dtype {
        hdf5::types::TypeDescriptor::VarLenUnicode => Ok(attr
            .read_scalar::<hdf5::types::VarLenUnicode>()?
            .as_str()
            .to_string()),
        hdf5::types::TypeDescriptor::VarLenAscii => Ok(attr
            .read_scalar::<hdf5::types::VarLenAscii>()?
            .as_str()
            .to_string()),
        _ => bail!("Extracting attribute; not a string, but {dtype}"),
    }
}

impl EdgePopulation {
    fn new(population: &hdf5::Group) -> Result<Self> {
        let name = ds_suffix(population)?;
        span!(Level::INFO, "edge population {name}");
        let size = population.dataset("edge_type_id")?.size();
        let type_ids =
            get_int_dataset::<u32>(population, "edge_type_id", size).with_context(|| {
                format!("Extracting type ids from population {name} of size {size}")
            })?;
        let group_ids =
            get_int_dataset::<u32>(population, "edge_group_id", size).with_context(|| {
                format!("Extracting group ids from population {name} of size {size}")
            })?;
        let group_indices = get_int_dataset::<u32>(population, "edge_group_index", size)
            .with_context(|| {
                format!("Extracting group indices from population {name} of size {size}")
            })?;
        let sources = population
            .dataset("source_node_id")
            .with_context(|| format!("Extracting source indices from population {name}"))?;
        let source_ids = get_int_array::<u32>(&sources, size)
            .with_context(|| format!("Extracting source ids from population {name}"))?;
        let source_pop = sources.attr("node_population").with_context(|| {
            format!("Extracting source population from population {name}; not found")
        })?;
        let source_pop = read_string_attr(&source_pop)?;
        let targets = population
            .dataset("target_node_id")
            .with_context(|| format!("Extracting target indices from population {name}"))?;

        let target_ids = get_int_array::<u32>(&targets, targets.size())
            .with_context(|| format!("Extracting target ids from population {name}"))?;
        let target_pop = targets.attr("node_population").with_context(|| {
            format!("Extracting target population from population {name}; not found")
        })?;
        let target_pop = read_string_attr(&target_pop)?;
        if size != target_ids.len() {
            bail!("Population {name} has mismatched #type_ids ./. #target_ids")
        }
        event!(name: "Edges", Level::INFO, "{name} #edges={size}");
        let mut group_id = 0;
        let mut groups = Vec::new();
        while let Ok(group) = population.group(&format!("{group_id}")) {
            event!(name: "EdgeGroup", Level::INFO, "group={group_id}");
            let mut dynamics = Map::new();
            if let Ok(dynamics_params) = group.group("dynamics_params") {
                for param in dynamics_params.datasets()?.iter() {
                    let values = get_float_array_unsized::<f64>(param)?.1;
                    let name: Box<str> = ds_suffix(param)?.into();
                    dynamics.insert(name, values);
                }
            }

            let x = if let Ok(ds) = group.dataset("afferent_section_xcoords") {
                Some(get_float_array_unsized(&ds)?.1)
            } else {
                None
            };
            let y = if let Ok(ds) = group.dataset("afferent_section_ycoords") {
                Some(get_float_array_unsized(&ds)?.1)
            } else {
                None
            };
            let z = if let Ok(ds) = group.dataset("afferent_section_zcoords") {
                Some(get_float_array_unsized(&ds)?.1)
            } else {
                None
            };
            let delay = if let Ok(ds) = group.dataset("delay") {
                Some(get_float_array_unsized(&ds)?.1)
            } else {
                None
            };
            let weight = if let Ok(ds) = group.dataset("syn_weight") {
                Some(get_float_array_unsized(&ds)?.1)
            } else {
                None
            };
            groups.push(EdgeGroup {
                id: group_id,
                x,
                y,
                z,
                delay,
                weight,
                dynamics,
            });
            group_id += 1;
        }

        Ok(Self {
            name,
            size,
            type_ids,
            group_ids,
            source_ids,
            source_pop,
            target_ids,
            target_pop,
            group_indices,
            groups,
        })
    }
}

#[derive(Debug, Default)]
pub struct EdgeList {
    types: Vec<EdgeType>,
    populations: Vec<EdgePopulation>,
}

/// One required per-edge value: is it present, and if not, where it should have
/// come from. `have` is the group's dataset, `column` the edge-type column that
/// can stand in for the whole population, `max_index` the largest group index the
/// edges of this pair address.
fn one_value(
    what: &'static str,
    dataset: &str,
    column: &str,
    have: Option<&Vec<f32>>,
    ty: &EdgeType,
    max_index: usize,
) -> Option<(&'static str, String)> {
    match have {
        Some(ds) if ds.len() > max_index => None,
        Some(ds) => Some((
            what,
            format!(
                "{dataset} has {} entries, index {max_index} is needed",
                ds.len()
            ),
        )),
        None if ty.attributes.get(column).is_some_and(|a| !is_sentinel(a)) => None,
        None => Some((
            what,
            format!(
                "no {dataset} dataset in the edge group, and no {column} column in the edge types file"
            ),
        )),
    }
}

/// What `reify_edges` will not be able to fill in for an edge of type `ty` in
/// `group` (W1.8).
fn missing_edge_values(
    group: Option<&EdgeGroup>,
    ty: &EdgeType,
    max_index: usize,
) -> Vec<(&'static str, String)> {
    // A synapse position needs all three coordinates, so they are collected into
    // one deficit naming exactly which are absent.
    let mut coords = Vec::new();
    for (dataset, have) in [
        ("afferent_section_xcoords", group.and_then(|g| g.x.as_ref())),
        ("afferent_section_ycoords", group.and_then(|g| g.y.as_ref())),
        ("afferent_section_zcoords", group.and_then(|g| g.z.as_ref())),
    ] {
        if let Some((_, why)) = one_value("synapse position", dataset, dataset, have, ty, max_index)
        {
            coords.push(format!("{dataset}: {why}"));
        }
    }
    let mut missing = Vec::new();
    if !coords.is_empty() {
        missing.push(("synapse position", coords.join("; ")));
    }
    for (what, dataset) in [
        ("synaptic weight", "syn_weight"),
        ("conduction delay", "delay"),
    ] {
        let have = group.and_then(|g| match dataset {
            "syn_weight" => g.weight.as_ref(),
            _ => g.delay.as_ref(),
        });
        if let Some(deficit) = one_value(what, dataset, dataset, have, ty, max_index) {
            missing.push(deficit);
        }
    }
    missing
}

/// Refuse an edge population that cannot place its synapses, once per population
/// and with the number of affected edges (W1.8).
///
/// Staying fatal is the decision, not the accident: in the bundle a synapse *is*
/// its position, so a build that carried on would produce a network whose
/// connections sit somewhere other than where the model puts them. What was wrong
/// was the granularity — the message came from the first offending edge index
/// inside `reify_edges`, so a population missing a whole column read as one bad
/// edge, and only the Readme said which datasets are required.
fn check_edge_placement(populations: &[EdgePopulation], types: &[EdgeType]) -> Result<()> {
    let mut reports = Vec::new();
    for pop in populations {
        // Edges per (type, group) pair, and the largest group index that pair
        // addresses.
        let mut pairs: Map<(u32, u32), (usize, usize)> = Map::new();
        // All three datasets were checked to have the same length when the
        // population was read, so one index addresses all of them.
        for edge in 0..pop.type_ids.len() {
            let entry = pairs
                .entry((pop.type_ids[edge], pop.group_ids[edge]))
                .or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.max(pop.group_indices[edge] as usize);
        }
        let mut lines = Vec::new();
        for ((type_id, group_id), (edges, max_index)) in &pairs {
            // A type that is not in the table at all is reported by the lookup in
            // `reify_edges`, which names the edge; it is not a placement problem.
            let Some(ty) = types.iter().find(|t| t.type_id == *type_id) else {
                continue;
            };
            let group = pop.groups.iter().find(|g| g.id == *group_id);
            if group.is_none() {
                lines.push(format!(
                    "edge type {type_id}: there is no edge group {group_id} in this population, so \
                     nothing can be read for {edges} edges"
                ));
                continue;
            }
            for (what, why) in missing_edge_values(group, ty, *max_index) {
                lines.push(format!(
                    "edge type {type_id} of edge group {group_id}: no {what} for {edges} edges \
                     ({why})"
                ));
            }
        }
        if !lines.is_empty() {
            reports.push(format!(
                "edge population {} ({} edges):\n  {}",
                pop.name,
                pop.size,
                lines.join("\n  ")
            ));
        }
    }
    if !reports.is_empty() {
        bail!(
            "These edge populations cannot place their synapses:\n\n{}\n\nPosition, weight and \
             delay are part of the translation, not decoration: without them cantata would build a \
             network whose connections sit in the wrong place or are absent, so the build stops \
             here. Either add the listed datasets under /edges/<population>/<group>/, or give them \
             as columns of the edge types file, which sets one value per edge type.",
            reports.join("\n\n")
        );
    }
    Ok(())
}

impl EdgeList {
    fn new(edges: &raw::Edges) -> Result<Self> {
        let path = &edges.types;
        let path = std::path::PathBuf::from_str(&edges.types)
            .map_err(anyhow::Error::from)
            .and_then(|p| p.canonicalize().map_err(anyhow::Error::from))
            .with_context(|| format!("Resolving edge types {path}"))?;
        let rd = std::io::BufReader::with_capacity(
            1024 * 1024,
            File::open(&path).with_context(|| format!("Opening {path:?}"))?,
        );
        let mut types = read_type_table::<EdgeType, _>(rd, &path)
            .with_context(|| format!("Parsing edge types {path:?}"))?;
        let mut dropped = Map::new();
        types.iter_mut().for_each(|ty| ty.clean_up(&mut dropped));
        report_sentinels(&dropped, "edge types", &path);

        let path = &edges.edges;
        let path = std::path::PathBuf::from_str(&edges.edges)
            .map_err(anyhow::Error::from)
            .and_then(|p| p.canonicalize().map_err(anyhow::Error::from))
            .with_context(|| format!("Resolving edge instances {path}"))?;
        let edge_instance_file = hdf5::file::File::open(&path)?;
        let edges = edge_instance_file.group("edges")?;
        let populations = edges
            .groups()
            .with_context(|| "Opening population list".to_string())?
            .iter()
            .map(EdgePopulation::new)
            .collect::<Result<Vec<_>>>()?;
        check_edge_placement(&populations, &types)?;
        Ok(Self { types, populations })
    }
}

#[derive(Debug, Clone)]
pub struct Edge {
    pub src_gid: u32,
    pub source: (u32, f32),
    pub target: (f32, f32, f32),
    pub mech: Option<Box<str>>,
    pub delay: f32,
    pub weight: f32,
    pub dynamics: Map<Box<str>, f64>,
}

/// Reified node, containing all information we currently have
#[derive(Debug)]
pub struct Node {
    /// globally (!) unique id
    pub gid: usize,
    /// owning population
    pub pop: Box<str>,
    /// id within the population
    pub node_id: u32,
    /// id of containing group.
    pub group_id: u32,
    /// index within the group
    pub group_index: u32,
    /// id of node type in population used to instantiate.
    pub node_type_id: u32,
    /// node type used to instantiate
    pub node_type: NodeType,
    /// Dynamics parameters extracted from the population.
    pub dynamics: Map<Box<str>, f64>,
    /// Custom parameters extracted from the population.
    pub custom: Map<Box<str>, f64>,
    /// Node position coordinates (x, y, z)
    pub position: (f64, f64, f64),
    /// Node rotation angles (rotation_angle_xaxis, rotation_angle_yaxis, rotation_angle_zaxis)
    pub rotation: (f64, f64, f64),
}

/// Bookeeping: index into top-level structure, ie population `pop` is stored at
/// node_lists[pop.list_index].populations[pop.pop_index]. The cells in this
/// population have identifiers in the range [start, start + size)
#[derive(Debug)]
pub struct PopId {
    /// Index into the containing {node, edge}_list
    pub list_index: usize,
    /// Index into the containing population list
    pub pop_index: usize,
    /// GID of first cell in this population
    pub start: usize,
    /// Number of cells in this population
    pub size: usize,
}

impl PopId {
    fn new_nodes(lid: usize, pid: usize, start: usize, pop: &NodePopulation) -> Result<Self> {
        Ok(PopId {
            list_index: lid,
            pop_index: pid,
            start,
            size: pop.size,
        })
    }

    fn new_edges(lid: usize, pid: usize, start: usize, pop: &EdgePopulation) -> Result<Self> {
        Ok(PopId {
            list_index: lid,
            pop_index: pid,
            start,
            size: pop.size,
        })
    }
}

#[derive(Debug)]
pub struct GlobalProperties {
    pub celsius: f64,
    pub v_init: f64,
}

/// The spike threshold used when a config does not set `run.spike_threshold`
/// (W1.9): −15 mV.
///
/// A bundle stores one number and Arbor needs it to place a
/// `threshold_detector`, so "the model or simulator chooses" (what the schema
/// comment says) is not available at build time. The value is not a guess: every
/// one of the 45 configs in the two upstream example sets that *does* set
/// `run.spike_threshold` sets it to -15. A build that had to fall back says so,
/// and `--spike-threshold` overrides it.
pub const DEFAULT_SPIKE_THRESHOLD_MV: f64 = -15.0;

/// Which statement set the spike threshold (W1.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdSource {
    /// `--spike-threshold`
    Cli,
    /// the config's `run.spike_threshold`
    Config,
    /// [`DEFAULT_SPIKE_THRESHOLD_MV`], because neither did
    Default,
}

/// The spike threshold in effect for a build, and where it came from (W1.9).
///
/// `--spike-threshold` overrides the config; the config beats the default; the
/// default only speaks when neither has an opinion, and then says so.
pub fn spike_threshold(cli: Option<f64>, config: Option<f64>) -> (f64, ThresholdSource) {
    match (cli, config) {
        (Some(v), _) => (v, ThresholdSource::Cli),
        (None, Some(v)) => (v, ThresholdSource::Config),
        (None, None) => (DEFAULT_SPIKE_THRESHOLD_MV, ThresholdSource::Default),
    }
}

#[derive(Debug)]
pub struct Simulation {
    /// runtime
    pub tfinal: f64,
    /// timestep
    pub dt: f64,
    /// raw-ish node data
    pub node_lists: Vec<NodeList>,
    /// raw-ish edge data
    pub edge_lists: Vec<EdgeList>,
    /// GID from (population, id)
    pub node_population_to_gid: Map<(usize, u32), u32>,
    /// GID to (population, id)
    pub gid_to_node_population: Vec<(usize, u32)>,
    /// node population list, to avoid copying strings and storing the indices
    /// into node_list and population.
    pub node_populations: Vec<PopId>,
    /// reverse mapping Name -> Id
    pub node_population_ids: Map<Box<str>, usize>,
    /// Number of total cells
    pub size: usize,
    /// reportable variables per population id, each tagged with its report index
    pub reports: Map<u32, Vec<(usize, Probe)>>,
    /// the reports themselves, indexed by the tag index above
    pub report_table: Vec<ReportInfo>,
    /// current clamps
    pub iclamps: Map<u32, Vec<IClamp>>,
    /// CV discretization
    pub cv_policy: CVPolicy,
    /// threshold for spike generation
    pub spike_threshold: f64,
    /// cable cell global properties
    pub global_properties: Option<GlobalProperties>,
    /// components for delayed/lazy lookup
    pub components: Components,
}

#[derive(Debug, Clone)]
pub enum CVPolicy {
    Default,
    MaxExtent(f64),
}

/// What a runner needs to *sample* a report: when, how often, and where the
/// data goes. Resolved here, at build time, so the runner need not re-interpret
/// the SONATA report spec; unset fields take Arbor's defaults (from 0, to tstop,
/// at the simulation step).
#[derive(Debug, Clone, Serialize)]
pub struct ReportInfo {
    /// the report's key in `reports`
    pub name: String,
    /// first sample [ms]
    pub start: f64,
    /// last sample [ms]
    pub stop: f64,
    /// sampling interval [ms]
    pub dt: f64,
    /// as declared; writing it out is W2.5
    pub file_name: Option<String>,
    pub variable_name: String,
    pub module: String,
}

/// The probe a report asks for, looked up by the name the config spells.
///
/// SONATA asks for a mechanism variable and Arbor for a probe kind, and the two
/// vocabularies disagree: the membrane voltage is `v` in the mechanism and `V_m` in a
/// `multimeter_report`. Inferring the kind from the last letter — which is what this
/// replaces — got `cai` right by accident and made a guess of everything else, including
/// `i_membrane`, which is a current. So the table below is the ruling: a name outside it
/// is refused rather than skipped, because a probe of the wrong quantity reports a number
/// under the wrong label and a silently missing probe is worse (gate A2).
///
/// A concentration probe carries the SONATA spelling rather than the ion it names: the
/// spelling is what names the report's output file — `cai` and `cao` must not share one —
/// while the ion (`ca`) is what Arbor's mechanism is asked for, which the runner looks up
/// in `INT_CONC_IONS` and `EXT_CONC_IONS`. `tests/test_runner.py` fails if the two tables
/// drift.
///
/// `module` is consulted for one thing: an `extracellular` report asks for the field
/// *outside* the cell, and `v` there is not the membrane voltage but the extracellular
/// potential wearing the same name. Looking it up by variable name alone would translate it
/// into a probe of the wrong quantity, so the whole module is refused — cantata has no
/// extracellular probe to translate it into, whatever variable it carries.
fn parse_probe(variable_name: &str, module: &str, sections: &[String]) -> Result<Probe> {
    if module.eq_ignore_ascii_case("extracellular") {
        bail!(
            "module \"extracellular\" reports the field outside the cell, which is not a \
             quantity cantata can probe a cell for — under this module `v` is the \
             extracellular potential, not the membrane voltage. No variable is translated \
             under this module. Drop the report, or set \"enabled\": false on it to say that \
             it is deliberately not part of this run.",
        );
    }
    if matches!(variable_name, "v" | "V_m") {
        // No `sections` means no compartment to sample, which the voltage survives as a
        // whole-cell probe. `check_probe_matches_cells` is what makes that legal: it holds
        // the report to the cells that have no compartments to name.
        return Ok(if sections.is_empty() {
            Probe::Lif
        } else {
            Probe::CableVoltage(sections.to_vec())
        });
    }
    let side = match variable_name {
        "cai" | "nai" | "ki" => "internal",
        "cao" | "nao" | "ko" => "external",
        other => bail!(
            "{other:?} is not a quantity cantata can probe. Translated report variables \
             are \"v\" and \"V_m\" (membrane voltage), \"cai\", \"nai\" and \"ki\" \
             (internal ion concentration), and \"cao\", \"nao\" and \"ko\" (external \
             ion concentration). Drop the report, or set \"enabled\": false on it to say \
             that it is deliberately not part of this run.",
        ),
    };
    if sections.is_empty() {
        bail!(
            "Asks for {variable_name:?}, the {side} ion concentration, with no `sections` \
             to sample it in. A concentration lives in a compartment, so name one (for \
             example \"sections\": [\"soma\"]).",
        );
    }
    let name = variable_name.to_string();
    Ok(if side == "internal" {
        Probe::CableIntConc(name, sections.to_vec())
    } else {
        Probe::CableExtConc(name, sections.to_vec())
    })
}

#[derive(Debug, Clone)]
pub enum Probe {
    CableVoltage(Vec<String>),
    CableIntConc(String, Vec<String>),
    CableExtConc(String, Vec<String>),
    /// The whole cell, which is what a report with no `sections` asks for. The wire
    /// carries no location for it (`gen.rs` writes `None`), and that is only safe because
    /// `check_probe_matches_cells` keeps this variant away from cable cells, where a
    /// missing location has no reading.
    Lif,
}

/// The words a user needs for a cell kind, in the same order the kinds are numbered.
///
/// `plural` matters because the messages count offenders: "1 of its cells is a LIF cell"
/// and "2 of its cells are LIF cells" are both right, and neither wording fits the other.
fn kind_words(kind: u32, plural: bool) -> &'static str {
    match (kind, plural) {
        (KIND_CABLE, false) => "a cable cell",
        (KIND_CABLE, true) => "cable cells",
        (KIND_LIF, false) => "a LIF cell",
        (KIND_LIF, true) => "LIF cells",
        (KIND_SOURCE, false) => "a spike source",
        (KIND_SOURCE, true) => "spike sources",
        (_, false) => "a cell of a kind cantata did not write",
        (_, true) => "cells of a kind cantata did not write",
    }
}

/// "is" or "are", for the subject "<n> of the cells", which is singular exactly when one
/// cell is involved.
fn is_are(n: usize) -> &'static str {
    if n == 1 { "is" } else { "are" }
}

/// A probe must be able to sample the cells it lands on (W1.7).
///
/// The runner picks its locset from the *cell kind*, not from the probe, so a mismatch is
/// invisible here and a wrong number there: a whole-cell probe on a cable cell interpolated
/// a location of `None` into `(region "None")`, and a section list on a LIF cell was dropped
/// on the floor while the report went out as if it had been sampled. A spike source has no
/// state to sample at all. So the probe's shape decides the kind every cell it covers must
/// have: `Probe::Lif` wants the compartment-less kind, anything that names sections wants
/// cable cells.
///
/// `cells` is `(gid, cell kind, population name)` per covered cell. The offenders are
/// aggregated per population, and each kind present gets its own way out, because the fix
/// for a cable cell (name the sections) is the opposite of the fix for a LIF cell (drop
/// them).
fn check_probe_matches_cells(probe: &Probe, cells: &[(u32, u32, &str)]) -> Result<()> {
    let whole_cell = matches!(probe, Probe::Lif);
    let want = if whole_cell { KIND_LIF } else { KIND_CABLE };
    let (report, kinds, bad) = offender_lines(cells, |kind| kind == want);
    if bad == 0 {
        return Ok(());
    }
    let asked = if whole_cell {
        "names no `sections`, so it samples the whole cell — a quantity only a cell with no \
         compartments has"
    } else {
        "names `sections` to sample, which only a cable cell has compartments for"
    };
    let mut hints = String::new();
    for kind in &kinds {
        hints.push_str(probe_hint(*kind));
        hints.push('\n');
    }
    bail!(
        "{asked}, but {bad} of the {} cells it covers cannot be probed that way:{report}\n\
         {hints}Or narrow `cells` to the populations that fit the report as written.",
        cells.len(),
    );
}

/// A current clamp is driven through a compartment, so it can only land on a cell that
/// has compartments (W1.18).
///
/// `gen.rs` writes `current_clamps` for every gid an input's node set resolves to, and
/// the runner reads that map only while it builds a cable cell: a clamp on a LIF cell or
/// a spike source is written into the chunk, never read back, and the stimulus
/// disappears without a word. The runner states the invariant in a comment on the field
/// (`must only be set if kind[gid] == cable`) and nothing on either side enforced it, so
/// a stimulus the config paid for was the one translation loss no check existed to
/// catch. Offenders are aggregated as a report's are, but the way out is always the
/// same here: narrow the node set. No field like `sections` can rescue a cell that has
/// no compartments.
fn check_clamp_targets_cells(input: &str, cells: &[(u32, u32, &str)]) -> Result<()> {
    let (report, kinds, bad) = offender_lines(cells, |kind| kind == KIND_CABLE);
    if bad == 0 {
        return Ok(());
    }
    let mut hints = String::new();
    for kind in &kinds {
        let hint = match *kind {
            KIND_LIF => {
                "  a LIF cell has no compartments to inject into: an i_clamp cannot reach it"
            }
            _ => {
                "  a spike source emits spikes and has no state to inject into: leave it \
                  out of the input's `node_set`"
            }
        };
        hints.push_str(hint);
        hints.push('\n');
    }
    bail!(
        "current clamp {input:?} drives a cell through a compartment, which only a cable \
         cell has, but {bad} of the {} cells its node set resolves to {} not \
         {}:{report}\n{hints}Or narrow the input's `node_set` to cable cells.",
        cells.len(),
        is_are(bad),
        kind_words(KIND_CABLE, bad != 1),
    );
}

/// The cells a build-time check cannot accept, grouped per population.
///
/// Returns the report lines, the kinds present in first-seen order, and the total count
/// of offenders. Each line names the population, how many of its cells are involved, and
/// one gid to go and look at: a report or input spanning twelve populations is fixed
/// population by population, not gid by gid. All offenders are reported at once, so a
/// config with three unusable populations costs one edit round instead of three.
fn offender_lines(
    cells: &[(u32, u32, &str)],
    accept: impl Fn(u32) -> bool,
) -> (String, Vec<u32>, usize) {
    // (population, kind) -> how many of its cells this accounts for, plus one example.
    let mut groups: Map<(&str, u32), (usize, u32)> = Map::new();
    for (gid, kind, population) in cells {
        if !accept(*kind) {
            let entry = groups.entry((population, *kind)).or_insert((0, *gid));
            entry.0 += 1;
        }
    }
    let mut report = String::new();
    let mut kinds = Vec::new();
    let mut bad = 0usize;
    for ((population, kind), (count, gid)) in &groups {
        bad += count;
        if !kinds.contains(kind) {
            kinds.push(*kind);
        }
        report.push_str(&format!(
            "\n  population {population:?}: {count} of its cells {} {}, e.g. gid {gid}",
            is_are(*count),
            kind_words(*kind, *count != 1)
        ));
    }
    (report, kinds, bad)
}

/// The way out for one kind of cell that cannot carry a probe. The two repairs are
/// opposites — a cable cell needs `sections` named, a LIF cell needs them dropped — so
/// the line depends on the kind of the offending cell, not on how the report was
/// written.
fn probe_hint(kind: u32) -> &'static str {
    match kind {
        KIND_CABLE => "  to sample a cable cell, say which compartments: \"sections\": [\"soma\"]",
        KIND_LIF => "  a LIF cell has no compartments: drop \"sections\" to probe it as a whole",
        _ => {
            "  a spike source records spikes and has no state to probe: leave it out of \
              the report's `cells`"
        }
    }
}

#[allow(non_snake_case)]
#[derive(Debug, Clone)]
pub struct IClamp {
    pub amplitude_nA: f64,
    pub delay_ms: f64,
    pub duration_ms: f64,
    pub tag: usize,
    pub location: String,
}

/// The SONATA spike data a simulation config asks for.
#[derive(Debug)]
pub struct SonataSpikes {
    /// node_set/population name -> node_id -> spike times [ms], ascending
    pub trains: Map<Box<str>, Map<u32, Vec<f64>>>,
    /// the spike files this was read from, resolved, sorted, deduplicated
    pub source_files: Vec<String>,
}

/// The spike trains of one SONATA spike-file group, as read from disk.
#[derive(Debug)]
struct TrainGroup {
    /// node_id -> spike times [ms], ascending iff `sorted`
    trains: Map<u32, Vec<f64>>,
    /// number of files merged into this group
    files: usize,
    /// the single contributing file claimed `by_id` ordering, so the per-train
    /// sort can be skipped
    sorted: bool,
}

/// The `module` values a SONATA spike input may name (W1.2).
///
/// `h5` is what the Allen examples actually ship, and it holds the same
/// `/spikes/<population>/{node_ids,timestamps}` layout as `sonata`, so the two
/// are read identically. Refusing `h5` over a name lost 14 corpus configs.
pub const SPIKE_MODULES: [&str; 2] = ["sonata", "h5"];

/// W1.2: is this spike-input module one whose layout cantata can read? The
/// error lists the accepted values, because the corpus values that trip this
/// (`ecephys_probe`, `csv`) cannot be guessed from `Unknown module`.
fn check_spike_module(module: &str) -> Result<()> {
    if SPIKE_MODULES.contains(&module) {
        Ok(())
    } else {
        bail!(
            "Spike input module {module:?} is not readable; readable modules are \
             {SPIKE_MODULES:?} (both store /spikes/<population>/node_ids and \
             /spikes/<population>/timestamps)."
        )
    }
}

/// Read all `input_type: "spikes"` entries of a simulation config.
///
/// Keys are the `node_set` names of the inputs. SONATA per spec requires a
/// spike group named after the *population*, and cantata additionally requires
/// the node_set name to equal that population — so this conflates spike-file
/// group name, node-set name and population name, as it always has. Multiple
/// `input_file`s (and multiple inputs sharing a node set) are *unioned*.
///
/// The result is the invariant `SpikeChunk` needs: every train is sorted
/// ascending by time, ties in append (= file) order.
pub fn read_sonata_spikes(components: &Components, inputs: &raw::Inputs) -> Result<SonataSpikes> {
    let mut groups: Map<Box<str>, TrainGroup> = Map::new();
    let mut source_files = Vec::new();
    for (name, entry) in inputs {
        if let Some(raw::Input::Spikes {
            module,
            input_file,
            node_set,
        }) = entry.input()
        {
            check_spike_module(module).with_context(|| format!("Checking input {name:?}"))?;
            let node_set_name: Box<str> = match node_set {
                raw::NodeSet::Name(name) => name.as_str().into(),
                other => bail!("NodeSet on spikes must be a named reference, is {other:?}"),
            };
            let group = groups
                .entry(node_set_name.clone())
                .or_insert_with(|| TrainGroup {
                    trains: Map::new(),
                    files: 0,
                    sorted: true,
                });
            for ifn in input_file {
                let ifn = find_component(ifn, components)
                    .with_context(|| format!("Searching spike file {ifn}"))?;
                let file = hdf5::file::File::open(&ifn)
                    .with_context(|| format!("Opening spike file {ifn:?}"))?;
                let spikes = file
                    .group("spikes")
                    .with_context(|| format!("Spike file {:?} has no /spikes group", ifn))?;
                let spikes = spikes.group(node_set_name.as_ref()).with_context(|| {
                    format!(
                        "Spike file {:?} has no group /spikes/{}; spike groups are named after the \
                         node population, which must also be the node_set name of the input \
                         (available: {:?})",
                        ifn,
                        node_set_name,
                        spikes.groups().map(|g| names_of(&g)).unwrap_or_default()
                    )
                })?;
                // SONATA: /spikes/<pop> may carry a `sorting` attribute. Only
                // `by_id` implies ascending per-node timestamps.
                let trusted = match spike_sorting(&spikes) {
                    Some(s) if s == "by_id" => true,
                    Some(s) if s == "none" || s == "by_time" => false,
                    Some(s) => {
                        tracing::warn!(
                            "Spike file {:?} has unknown sorting <{s}>; treating as unsorted.",
                            ifn
                        );
                        false
                    }
                    None => false,
                };
                let (size, nodes) = get_int_dataset_unsized::<u32>(&spikes, "node_ids")
                    .with_context(|| format!("Reading node_ids from {ifn:?}"))?;
                let times = get_float_dataset::<f64>(&spikes, "timestamps", size)
                    .with_context(|| format!("Reading timestamps from {ifn:?}"))?;
                if times.len() != nodes.len() {
                    bail!(
                        "Virtual spike data for {node_set_name} in {ifn:?} has {} timestamps but \
                         {} node_ids",
                        times.len(),
                        nodes.len()
                    );
                }
                for (id, ts) in nodes.iter().zip(times.iter()) {
                    group.trains.entry(*id).or_default().push(*ts);
                }
                // Sorting claims are only usable for a node set fed by exactly
                // one file: a union of two sorted files is not sorted.
                group.files += 1;
                group.sorted = group.files == 1 && trusted;
                source_files.push(ifn.to_string_lossy().into_owned());
            }
        }
    }

    let mut res = Map::new();
    for (set, group) in groups {
        let TrainGroup {
            mut trains, sorted, ..
        } = group;
        if !sorted {
            // Same order-preserving sort as before: ascending, ties keep their
            // append order (Rust's sort_by is stable).
            trains.values_mut().for_each(|ts| {
                ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            });
        }
        res.insert(set, trains);
    }
    source_files.sort();
    source_files.dedup();
    Ok(SonataSpikes {
        trains: res,
        source_files,
    })
}

/// List the names of the child groups of `g`.
fn names_of(g: &[hdf5::Group]) -> Vec<String> {
    g.iter()
        .map(|g| g.name().rsplit_once('/').unwrap_or(("", "")).1.to_string())
        .collect()
}

/// The optional `sorting` attribute of a /spikes/<pop> group, if it is a string.
fn spike_sorting(group: &hdf5::Group) -> Option<String> {
    let attr = group.attr("sorting").ok()?;
    read_string_attr(&attr).ok()
}

impl Simulation {
    pub fn new(sim: &raw::Simulation) -> Result<Self> {
        span!(Level::INFO, "Building simulation from raw");
        let mut edge_lists = Vec::new();
        let mut edge_populations = Vec::new();
        let mut start = 0;
        for (lid, edges) in sim.network.edges.iter().enumerate() {
            let mut edge_list = EdgeList::new(edges)?;
            for ty in edge_list.types.iter_mut() {
                if let Some(Attribute::String(name)) = ty.attributes.get("dynamics_params") {
                    let fname = find_component(name, &sim.components)?;
                    let fdata =
                        std::io::BufReader::with_capacity(1024 * 1024, std::fs::File::open(fname)?);
                    let fdata: Map<Box<str>, serde_json::Value> = serde_json::from_reader(fdata)
                        .with_context(|| format!("Parsing JSON from {name}"))?;
                    let mut param = fdata
                        .into_iter()
                        .filter_map(|(k, v)| v.as_f64().map(|v| (k.clone(), v)))
                        .collect();
                    ty.dynamics.append(&mut param);
                }
            }
            for (pid, population) in edge_list.populations.iter().enumerate() {
                edge_populations.push(PopId::new_edges(lid, pid, start, population)?);
                start += population.size;
            }
            edge_lists.push(edge_list);
        }

        let mut gid = 0;
        let mut start = 0;
        let mut node_population_to_gid = Map::new();
        let mut node_population_ids = Map::new();
        let mut gid_to_node_population = Vec::new();
        let mut node_populations = Vec::new();
        let mut node_lists = sim
            .network
            .nodes
            .iter()
            .map(NodeList::new)
            .collect::<Result<Vec<_>>>()?;
        for (lid, node_list) in node_lists.iter_mut().enumerate() {
            for ty in node_list.types.iter_mut() {
                match &ty.model_type {
                    ModelType::Biophysical { attributes, .. }
                    | ModelType::Single { attributes, .. }
                    | ModelType::Point { attributes, .. }
                    | ModelType::Virtual { attributes, .. } => {
                        if let Some(Attribute::String(name)) = attributes.get("dynamics_params") {
                            let fname = find_component(name, &sim.components)?;
                            let fdata = std::io::BufReader::with_capacity(
                                1024 * 1024,
                                std::fs::File::open(fname)?,
                            );
                            let fdata =
                                serde_json::from_reader::<_, Map<String, serde_json::Value>>(fdata)
                                    .with_context(|| format!("Parsing JSON from {name}"))?
                                    .into_iter()
                                    .filter_map(|(k, v)| {
                                        v.as_f64().map(|v| (k.into_boxed_str(), v))
                                    });
                            ty.dynamics.extend(fdata);
                        }
                    }
                }
            }
            for (pid, population) in node_list.populations.iter().enumerate() {
                let pop_idx = node_populations.len();
                node_populations.push(PopId::new_nodes(lid, pid, start, population)?);
                node_population_ids.insert(population.name.to_string().into_boxed_str(), pop_idx);
                for nid in &population.node_ids {
                    node_population_to_gid.insert((pop_idx, *nid), gid);
                    gid_to_node_population.push((pop_idx, *nid));
                    gid += 1;
                }
                start += population.size;
            }
        }

        let cv_policy = if let Some(d) = sim.run.dl {
            CVPolicy::MaxExtent(d)
        } else {
            CVPolicy::Default
        };

        let global_properties =
            if let raw::Conditions::Detailled { celsius, v_init } = sim.conditions {
                Some(GlobalProperties { celsius, v_init })
            } else {
                None
            };

        event!(name: "Raw2SimDone", Level::INFO, "Instantiated simulation with {start} nodes.");

        // W1.9: the threshold is a bundle field, so it has to exist. A config
        // without one gets the documented default and is told about it; `build`
        // resolves `--spike-threshold` over the top of this before it gets here.
        let (spike_threshold, threshold_from) = spike_threshold(None, sim.run.spike_threshold);
        if threshold_from == ThresholdSource::Default {
            eprintln!(
                "[NOTE] this config sets no run.spike_threshold: using the documented default \
                 {DEFAULT_SPIKE_THRESHOLD_MV} mV. Override it with --spike-threshold."
            );
        }

        let mut res = Self {
            tfinal: sim.run.tstop,
            dt: sim.run.dt,
            node_lists,
            edge_lists,
            gid_to_node_population,
            node_population_to_gid,
            node_populations,
            node_population_ids,
            reports: Default::default(),
            report_table: Default::default(),
            iclamps: Default::default(),
            cv_policy,
            global_properties,
            components: sim.components.clone(),
            size: start,
            spike_threshold,
        };

        res.read_reports(&sim.reports)?;
        res.read_iclamps(&sim.inputs)?;

        Ok(res)
    }

    fn read_reports(&mut self, reports: &Map<String, raw::Report>) -> Result<()> {
        for (name, report) in reports.iter() {
            let raw::Report {
                cells,
                variable_name,
                module,
                sections,
                start_time,
                end_time,
                dt,
                unit: _,
                file_name,
                enabled,
            } = report;
            if !*enabled {
                continue;
            }
            let context = format!("Checking report {name:?} (module {module:?})");
            let probe =
                parse_probe(variable_name, module, sections).with_context(|| context.clone())?;
            let gids = self.resolve_nodeset(cells)?;
            // A probe has to be able to sample the cells it is attached to. The runner
            // builds its locset from the cell kind and not from the probe, so a mismatch
            // here is a location that does not exist or a section list quietly ignored.
            let covered = self.covered_kinds(&gids).with_context(|| context.clone())?;
            check_probe_matches_cells(&probe, &covered).with_context(|| context)?;
            // The runner addresses probes by (gid, tag), the tag being this
            // index into the table, so a report's schedule travels with it.
            let index = self.report_table.len();
            self.report_table.push(ReportInfo {
                name: name.clone(),
                start: start_time.unwrap_or(0.0),
                stop: end_time.unwrap_or(self.tfinal),
                dt: dt.unwrap_or(self.dt),
                file_name: file_name.clone(),
                variable_name: variable_name.clone(),
                module: module.clone(),
            });
            for gid in gids {
                self.reports
                    .entry(gid)
                    .or_default()
                    .push((index, probe.clone()));
            }
        }
        Ok(())
    }

    /// The cell kind and population name of every gid a report covers, as
    /// `check_probe_matches_cells` wants them.
    fn covered_kinds(&self, gids: &[u32]) -> Result<Vec<(u32, u32, &str)>> {
        gids.iter()
            .map(|gid| {
                let kind = self.node_type(*gid as usize)?;
                let (pop_index, _) = self
                    .gid_to_node_population
                    .get(*gid as usize)
                    .ok_or_else(|| anyhow!("Unknown gid {gid}"))?;
                let PopId {
                    list_index,
                    pop_index: pop,
                    ..
                } = self.node_populations[*pop_index];
                let population: &str = &self.node_lists[list_index].populations[pop].name;
                Ok((*gid, kind, population))
            })
            .collect()
    }

    fn read_iclamps(&mut self, inputs: &raw::Inputs) -> Result<()> {
        let mut tag = 0;
        for (name, entry) in inputs {
            if let Some(raw::Input::CurrentClamp {
                amp,
                delay,
                duration,
                node_set,
                enabled,
                ..
            }) = entry.input()
            {
                if !enabled {
                    continue;
                }
                assert!(amp.len() == delay.len());
                assert!(amp.len() == duration.len());
                let set = node_set
                    .as_ref()
                    .ok_or_else(|| anyhow!("No nodeset given."))?;
                let gids = self.resolve_nodeset(set)?;
                // A clamp has to land on a cell that has compartments (W1.18): the
                // runner only reads `current_clamps` when it builds a cable cell, so on
                // any other kind the stimulus would be written out and never read.
                let covered = self
                    .covered_kinds(&gids)
                    .with_context(|| format!("current clamp input {name:?}"))?;
                check_clamp_targets_cells(name, &covered)?;
                // TODO find a better way here, there might be `electrode_file` present...
                let location = String::from("(location 0 0.5)");
                eprintln!("Using placeholder current clamp location {location} for {entry:?}.");
                for gid in gids.into_iter() {
                    for ix in 0..amp.len() {
                        let ic = IClamp {
                            amplitude_nA: amp[ix],
                            delay_ms: delay[ix],
                            duration_ms: duration[ix],
                            tag,
                            location: location.clone(),
                        };
                        self.iclamps.entry(gid).or_default().push(ic);
                        tag += 1;
                    }
                }
            }
        }
        Ok(())
    }

    fn resolve_nodeset(&self, cells: &raw::NodeSet) -> Result<Vec<u32>> {
        let res = match cells {
            raw::NodeSet::Name(nm) => {
                let pid = self
                    .node_population_ids
                    .get(nm.as_str())
                    .ok_or(anyhow!("Unkown population <{nm}>"))?;
                let PopId { start, size, .. } = self.node_populations[*pid];
                (start..start + size).map(|i| i as u32).collect()
            }
            raw::NodeSet::Basic { population, rules } => {
                let mut res = Vec::new();
                let pop = population
                    .as_ref()
                    .ok_or_else(|| anyhow!("Basic NodeSet {cells:?} has no population."))?;
                let pid = self
                    .node_population_ids
                    .get(pop.as_str())
                    .ok_or_else(|| anyhow!("Basic NodeSet refers to unknown population {pop}."))?;
                let PopId { start, size, .. } = &self.node_populations[*pid];
                for gid in *start..*start + *size {
                    let Node {
                        dynamics, custom, ..
                    } = self.reify_node(gid)?;
                    let mut pred = true;
                    for (k, vs) in rules.iter() {
                        // TODO Can we match on anything else?
                        if let Some(u) = dynamics.get(k.as_str()).or(custom.get(k.as_str())) {
                            match vs {
                                serde_json::Value::Number(v) => {
                                    let v = v.as_f64().ok_or_else(|| anyhow!("Basic NodeSet {cells:?} has non-float number for param {k}."))?;
                                    pred &= v == *u;
                                }
                                serde_json::Value::Array(vs) => {
                                    // Array filters are true if any value matches
                                    let mut found = false;
                                    for v in vs {
                                        let v = v.as_f64().ok_or_else(|| anyhow!("Basic NodeSet {cells:?} has non-float number for param {k}."))?;
                                        found |= v == *u;
                                    }
                                    pred &= found;
                                }
                                _ => bail!(
                                    "Cannot match on a {vs:?} in BasicNodeSet, must be list or value."
                                ),
                            };
                        } else {
                            // TODO What happens if we do not match the parameter name here?
                            eprintln!(
                                "Note: paramter {k} was not found in node {gid}. Currently we reject such nodes. If you consider this a bug, please report it as such."
                            )
                        }
                    }
                    if pred {
                        res.push(gid as u32);
                    }
                }
                res
            }
            raw::NodeSet::Ids(vs) => vs.clone(),
            raw::NodeSet::Compound(nss) => {
                let mut res = Vec::new();
                for ns in nss {
                    res.append(&mut self.resolve_nodeset(ns)?);
                }
                res
            }
        };
        Ok(res)
    }

    pub fn reify_edges(&self, gid: usize) -> Result<Vec<Edge>> {
        let (node_pop_idx, node_id) = self
            .gid_to_node_population
            .get(gid)
            .ok_or_else(|| anyhow!("Unknown gid {gid}, must be in [0, {})", self.size))?;
        let node_pop_id = self
            .node_populations
            .get(*node_pop_idx)
            .ok_or_else(|| anyhow!("Missing edge population for id {}", node_pop_idx))?;
        let node_list = &self.node_lists[node_pop_id.list_index];
        let node_population = &node_list.populations[node_pop_id.pop_index];
        let target_population = &node_population.name;

        let mut incoming_edges = Vec::new();
        for edge_list in &self.edge_lists {
            for edge_population in edge_list
                .populations
                .iter()
                .filter(|p| p.target_pop.as_str() == target_population.as_ref())
            {
                let src_pop = &edge_population.source_pop;
                let src_idx = self
                    .node_population_ids
                    .get(src_pop.as_str())
                    .ok_or_else(|| anyhow!("Unknown population <{src_pop}>"))?;

                for (edge_index, _) in edge_population
                    .target_ids
                    .iter()
                    .enumerate()
                    .filter(|it| *it.1 == *node_id)
                {
                    let edge_index_error = || {
                        anyhow!(
                            "Index {} overruns size {} of population {}",
                            edge_index,
                            edge_population.size,
                            edge_population.name
                        )
                    };

                    let type_id = *edge_population
                        .type_ids
                        .get(edge_index)
                        .ok_or_else(edge_index_error)?;
                    let src_id = edge_population
                        .source_ids
                        .get(edge_index)
                        .ok_or_else(edge_index_error)?;
                    let src_gid = *self
                        .node_population_to_gid
                        .get(&(*src_idx, *src_id))
                        .ok_or_else(edge_index_error)?;
                    let edge_group_id = *edge_population
                        .group_ids
                        .get(edge_index)
                        .ok_or_else(edge_index_error)?;
                    let ty = edge_list
                        .types
                        .iter()
                        .find(|ty| ty.type_id == type_id)
                        .ok_or_else(|| {
                            anyhow!(
                                "Couldn't find edge type {type_id} in population {}",
                                edge_population.name
                            )
                        })?;
                    let edge_group = edge_population
                        .groups
                        .iter()
                        .find(|g| g.id == edge_group_id)
                        .ok_or_else(|| {
                            anyhow!(
                                "Couldn't find group id {edge_group_id} edge population {}",
                                edge_population.name
                            )
                        })?;
                    // index into group for this edge
                    let group_index = *edge_population
                        .group_indices
                        .get(edge_index)
                        .ok_or_else(||
                            anyhow!(
                                "Couldn't find index {edge_index} in group indices of edge population {}",
                                edge_population.name
                            )
                        )?;

                    // The two sources of a per-edge value: the group's dataset,
                    // and the edge type's column standing in for the whole
                    // population.
                    let column = |name: &str| match ty.attributes.get(name) {
                        Some(Attribute::Float(d)) => Some(*d as f32),
                        _ => None,
                    };
                    let absent = |what: &str| {
                        anyhow!(
                            "Edge {type_id} in population {} has no {what}: edge group \
                             {edge_group_id} carries no dataset for it and edge type {type_id} has \
                             no column for it.",
                            edge_population.name
                        )
                    };
                    // A dataset must reach this edge's index.
                    // `check_edge_placement` reports the usual cases once per
                    // population at read time; this is the net that makes a short
                    // dataset an error rather than a panic (A1).
                    let at = |ds: &[f32], dataset: &str| -> Result<f32> {
                        ds.get(group_index as usize).copied().ok_or_else(|| {
                            anyhow!(
                                "{dataset} of edge group {edge_group_id} in population {} has {} \
                                 entries; edge {edge_index} needs index {group_index}",
                                edge_population.name,
                                ds.len()
                            )
                        })
                    };

                    let delay = match edge_group.delay.as_ref() {
                        Some(ds) => at(ds, "delay")?,
                        None => column("delay").ok_or_else(|| absent("delay"))?,
                    };

                    let x = match edge_group.x.as_ref() {
                        Some(ds) => at(ds, "afferent_section_xcoords")?,
                        None => column("afferent_section_xcoords").ok_or_else(|| absent("x"))?,
                    };

                    let y = match edge_group.y.as_ref() {
                        Some(ds) => at(ds, "afferent_section_ycoords")?,
                        None => column("afferent_section_ycoords").ok_or_else(|| absent("y"))?,
                    };

                    let z = match edge_group.z.as_ref() {
                        Some(ds) => at(ds, "afferent_section_zcoords")?,
                        None => column("afferent_section_zcoords").ok_or_else(|| absent("z"))?,
                    };

                    let weight = match edge_group.weight.as_ref() {
                        Some(ds) => at(ds, "syn_weight")?,
                        None => column("syn_weight").ok_or_else(|| absent("weight"))?,
                    };

                    let mech = if let Some(s) = ty.attributes.get("model_template") {
                        if let Attribute::String(s) = s {
                            Some(s.clone().into_boxed_str())
                        } else {
                            bail!(
                                "Edge type {type_id} in population {} has non-string model",
                                edge_population.name
                            );
                        }
                    } else {
                        None
                    };

                    // NOTE: These are fixed for now
                    let src_pos = 0.5;
                    let src_id = 0u32;

                    // Construct dynamics parameters by merging the type level defaults with the group level overrides.
                    let mut dynamics = ty.dynamics.clone();
                    for (k, vs) in &edge_group.dynamics {
                        let v = vs[group_index as usize];
                        dynamics.insert(k.clone(), v);
                    }

                    incoming_edges.push(Edge {
                        src_gid,
                        source: (src_id, src_pos),
                        target: (x, y, z),
                        mech,
                        delay,
                        weight,
                        dynamics,
                    });
                }
            }
        }
        Ok(incoming_edges)
    }

    pub fn node_type(&self, gid: usize) -> Result<u32> {
        let (node_pop_idx, _node_id) = self
            .gid_to_node_population
            .get(gid)
            .ok_or_else(|| anyhow!("Unknown gid {gid}, must be in [0, {})", self.size))?;
        let node_pop_id = self
            .node_populations
            .get(*node_pop_idx)
            .ok_or_else(|| anyhow!("Missing node population for id {}", node_pop_idx))?;
        let node_list = &self.node_lists[node_pop_id.list_index];
        let node_population = &node_list.populations[node_pop_id.pop_index];
        let node_index = gid - node_pop_id.start;
        let node_index_error = || {
            anyhow!(
                "Index {} overruns size {} of population {}",
                node_index,
                node_pop_id.size,
                node_population.name
            )
        };
        let node_type_id = *node_population
            .type_ids
            .get(node_index)
            .ok_or_else(node_index_error)?;
        let node_type = node_list
            .types
            .iter()
            .find(|ty| ty.type_id == node_type_id)
            .ok_or_else(|| {
                anyhow!(
                    "Couldn't find node type {node_type_id} in population {}",
                    node_population.name
                )
            })?
            .clone();
        let ty = node_type.model_type.cell_kind().with_context(|| {
            format!(
                "Cell kind of gid {gid}: node type {node_type_id} in population {}",
                node_population.name
            )
        })?;
        Ok(ty)
    }

    /// The cell kind of every gid, in gid order.
    pub fn kinds(&self) -> Result<Vec<u32>> {
        (0..self.size).map(|gid| self.node_type(gid)).collect()
    }

    pub fn reify_node(&self, gid: usize) -> Result<Node> {
        let (node_pop_idx, _node_id) = self
            .gid_to_node_population
            .get(gid)
            .ok_or_else(|| anyhow!("Unknown gid {gid}, must be in [0, {})", self.size))?;
        let node_pop_id = self
            .node_populations
            .get(*node_pop_idx)
            .ok_or_else(|| anyhow!("Missing node population for id {}", node_pop_idx))?;
        let node_list = &self.node_lists[node_pop_id.list_index];
        let node_population = &node_list.populations[node_pop_id.pop_index];
        let node_index = gid - node_pop_id.start;

        // store pre-built error for later
        let node_index_error = || {
            anyhow!(
                "Index {} overruns size {} of population {}",
                node_index,
                node_pop_id.size,
                node_population.name
            )
        };
        let node_group_id = *node_population
            .group_ids
            .get(node_index)
            .ok_or_else(node_index_error)?;
        let node_type_id = *node_population
            .type_ids
            .get(node_index)
            .ok_or_else(node_index_error)?;
        let group_index = *node_population
            .group_indices
            .get(node_index)
            .ok_or_else(node_index_error)?;
        let node_type = node_list
            .types
            .iter()
            .find(|ty| ty.type_id == node_type_id)
            .ok_or_else(|| {
                anyhow!(
                    "Couldn't find node type {node_type_id} in population {}",
                    node_population.name
                )
            })?
            .clone();
        let group = node_population
            .groups
            .iter()
            .find(|g| g.id == node_group_id)
            .ok_or_else(|| {
                anyhow!(
                    "Couldn't find group id {node_group_id} node population {}",
                    node_population.name
                )
            })?;

        let mut dynamics: Map<Box<str>, _> = node_type.dynamics.clone();
        for (k, vs) in &group.dynamics {
            dynamics.insert(k.clone(), vs[group_index as usize]);
        }

        let mut custom: Map<Box<str>, _> = Map::new();
        for (k, v) in node_type.attributes() {
            if let Attribute::Float(v) = v {
                custom.insert(k.clone(), *v);
            }
        }
        for (k, vs) in group.custom.iter() {
            custom.insert(k.clone(), vs[group_index as usize]);
        }

        // Extract position coordinates (x, y, z)
        let get_cell_attributes = |c: &str| -> f64 {
            if let Some(cs) = group.custom.get(c) {
                cs[group_index as usize]
            } else if let Some(Attribute::Float(val)) = node_type.attributes().get(c) {
                *val
            } else {
                0.0 // default value
            }
        };
        let pos_x = get_cell_attributes("x");
        let pos_y = get_cell_attributes("y");
        let pos_z = get_cell_attributes("z");

        // Extract rotation angles
        let rot_x = get_cell_attributes("rotation_angle_xaxis");
        let rot_y = get_cell_attributes("rotation_angle_yaxis");
        let rot_z = get_cell_attributes("rotation_angle_zaxis");

        Ok(Node {
            gid,
            pop: node_population.name.clone(),
            group_id: node_group_id,
            node_id: node_index as u32,
            group_index,
            node_type_id,
            node_type,
            dynamics,
            custom,
            position: (pos_x, pos_y, pos_z),
            rotation: (rot_x, rot_y, rot_z),
        })
    }
}

#[cfg(test)]
mod tests {
    //! ALPHA-DESIGN.md §5.3/§5.4 coverage for the WP1 fixes that are decisions
    //! about already-parsed values: W1.2 (spike modules), W1.5 (model types),
    //! W1.6 (type-table sentinels), W1.7 (report probe kinds), W1.8 (edge
    //! placement), W1.9 (threshold).
    //!
    //! Each test's id is the work item it guards. Nothing here opens an HDF5
    //! file: these functions see what the readers already produced, so the
    //! fixtures are built in memory. The claims that need real datasets (a
    //! float64 `delay` read as float32, a `/spikes/<pop>` group) belong to the
    //! §5.3/§5.4 acceptance tests, which generate their files with h5py.

    use super::*;
    use std::io::Cursor;

    // -- fixtures -------------------------------------------------------------

    /// One row of a node types table, read the way the real file is read.
    fn node_type(row: &str) -> NodeType {
        let table = format!("node_type_id pop_name model_type model_template morphology\n{row}\n");
        let mut rows = read_type_table::<NodeType, _>(
            Cursor::new(table.as_bytes()),
            Path::new("node_types.csv"),
        )
        .expect("the fixture table must read");
        assert_eq!(rows.len(), 1);
        rows.pop().unwrap()
    }

    fn edge_type(id: u32, columns: &[(&str, Attribute)]) -> EdgeType {
        EdgeType {
            type_id: id,
            population: Some("local".into()),
            attributes: columns
                .iter()
                .map(|(k, v)| ((*k).into(), v.clone()))
                .collect(),
            dynamics: Map::new(),
        }
    }

    /// An edge group holding one dataset per name, each of its own length. The
    /// names here are short; the messages under test use the SONATA dataset names.
    fn edge_group(id: u32, columns: &[(&str, usize)]) -> EdgeGroup {
        let column = |name: &str| {
            columns
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, len)| (0..*len).map(|i| i as f32).collect::<Vec<f32>>())
        };
        EdgeGroup {
            id,
            x: column("xcoords"),
            y: column("ycoords"),
            z: column("zcoords"),
            weight: column("syn_weight"),
            delay: column("delay"),
            dynamics: Map::new(),
        }
    }

    /// An edge population of `edges` = (edge_type_id, edge_group_id,
    /// edge_group_index) triples.
    fn edge_population(
        name: &str,
        edges: &[(u32, u32, u32)],
        groups: Vec<EdgeGroup>,
    ) -> EdgePopulation {
        let n = edges.len();
        EdgePopulation {
            size: n,
            name: name.into(),
            source_pop: "a".into(),
            target_pop: "b".into(),
            type_ids: edges.iter().map(|e| e.0).collect(),
            group_ids: edges.iter().map(|e| e.1).collect(),
            source_ids: (0..n as u32).collect(),
            target_ids: (0..n as u32).collect(),
            group_indices: edges.iter().map(|e| e.2).collect(),
            groups,
        }
    }

    fn everything(len: usize) -> EdgeGroup {
        edge_group(
            0,
            &[
                ("xcoords", len),
                ("ycoords", len),
                ("zcoords", len),
                ("syn_weight", len),
                ("delay", len),
            ],
        )
    }

    // -- W1.2: spike input modules --------------------------------------------

    /// W1.2: `sonata` and `h5` are one reader, not two.
    ///
    /// 14 of the configs in the two upstream example sets that declare a spike
    /// input call the module `h5`, and both names spell the identical layout
    /// `/spikes/<population>/{node_ids,timestamps}`. Refusing the second name
    /// lost those configs over a label.
    #[test]
    fn w1_2_sonata_and_h5_are_the_same_reader() {
        assert_eq!(SPIKE_MODULES, ["sonata", "h5"]);
        for module in SPIKE_MODULES {
            check_spike_module(module).unwrap_or_else(|e| panic!("{module} must be read: {e}"));
        }
    }

    /// W1.2: any other module is refused, and the error says what is allowed.
    ///
    /// `ecephys_probe` (10 corpus configs) is the case that matters: it is a
    /// probe *report* layout, so guessing at it would be wrong even if the name
    /// were accepted. Case and spacing are part of the name, so `"Sonata"` is
    /// refused too rather than quietly normalised.
    #[test]
    fn w1_2_any_other_spike_module_is_refused_with_the_allowed_list() {
        for module in ["ecephys_probe", "csv", "Sonata", "sonata ", ""] {
            let err = check_spike_module(module)
                .expect_err(&format!("{module:?} must not be read as spikes"));
            let msg = err.to_string();
            for ok in SPIKE_MODULES {
                assert!(
                    msg.contains(ok),
                    "{module:?}: the message must list {ok}: {msg}"
                );
            }
            assert!(
                msg.contains("node_ids") || msg.contains("timestamps"),
                "{module:?}: the message must say what the accepted modules store: {msg}"
            );
        }
    }

    // -- W1.5: model types ----------------------------------------------------

    /// W1.5: each translated `model_type` becomes the cell kind cantata writes.
    #[test]
    fn w1_5_each_translated_type_becomes_its_cell_kind() {
        let cases = [
            (node_type("1 cells biophysical hh.oc m1.swc"), KIND_CABLE),
            (
                node_type("2 cells point_neuron expneuron.neuron NONE"),
                KIND_LIF,
            ),
            (node_type("3 cells virtual NONE NONE"), KIND_SOURCE),
        ];
        for (node, kind) in cases {
            let tag = node.model_type.tag();
            assert_eq!(node.model_type.cell_kind().unwrap(), kind, "{tag} drifted");
        }
    }

    /// `single_compartment` is an error, not a panic.
    #[test]
    fn w1_5_single_compartment_is_a_typed_error_and_not_a_panic() {
        let node = node_type("4 cells single_compartment hh_sc.oc m2.swc");
        assert_eq!(node.model_type.tag(), "single_compartment");
        let err = node
            .model_type
            .cell_kind()
            .expect_err("single_compartment is not translated");
        let msg = err.to_string();
        assert!(
            msg.contains("single_compartment"),
            "must name the type: {msg}"
        );
        for ok in TRANSLATED_MODEL_TYPES {
            assert!(msg.contains(ok), "must list {ok}: {msg}");
        }
    }

    /// W1.5: the tag out is the spelling a config uses, including for the alias.
    ///
    /// `point_process` is accepted as an alias of `point_neuron`; the tag it
    /// reports is the canonical one, which is what the error messages and the
    /// bundle quote.
    #[test]
    fn w1_5_the_alias_keeps_the_canonical_tag() {
        let node = node_type("5 cells point_process expneuron.neuron NONE");
        assert_eq!(node.model_type.tag(), "point_neuron");
        assert_eq!(node.model_type.cell_kind().unwrap(), KIND_LIF);
    }

    /// W1.5/W1.3: a row that will not deserialize names the file and the row.
    ///
    /// `population` (BMTK's rate-based cells) is the corpus case: the table was
    /// collected into one `Result`, so `unknown variant population` arrived with
    /// no row number and read as "this file is broken" instead of "row 7 of it".
    #[test]
    fn w1_5_an_unreadable_row_names_the_file_and_the_row() {
        let table = "node_type_id pop_name model_type model_template morphology\n\
                     1 cells biophysical hh.oc m1.swc\n\
                     2 cells population NONE NONE\n";
        let err = read_type_table::<NodeType, _>(
            Cursor::new(table.as_bytes()),
            Path::new("a/node_types.csv"),
        )
        .expect_err("an unknown model_type must not be skipped");
        let msg = err.to_string();
        assert!(msg.contains("data row 2"), "must count data rows: {msg}");
        assert!(msg.contains("node_types.csv"), "must name the file: {msg}");
        assert!(
            msg.contains("population"),
            "must quote the bad value: {msg}"
        );
    }

    /// W1.5: a well-formed table reads, and its extra columns survive.
    #[test]
    fn w1_5_a_good_table_reads_and_keeps_its_columns() {
        let table = "node_type_id pop_name model_type model_template morphology\n\
                     1 cells biophysical hh.oc m1.swc\n\
                     2 cells virtual NONE NONE\n";
        let rows = read_type_table::<NodeType, _>(
            Cursor::new(table.as_bytes()),
            Path::new("node_types.csv"),
        )
        .expect("two good rows must read");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].type_id, 1);
        assert_eq!(rows[0].population.as_deref(), Some("cells"));
        assert_eq!(rows[1].model_type.tag(), "virtual");
    }

    // -- W1.6: sentinel type-table values -------------------------------------

    /// W1.6: every spelling of "no value" in circulation is one.
    ///
    /// `NULL` and `NONE` both appear in Allen's `cortex_node_types.csv`, and only
    /// the literal `NULL` was dropped, so `NONE` went on to become a resource
    /// lookup — `Couldn't find required resource NONE`, which reads as a missing
    /// file. A value that merely *starts* with a sentinel is a real value, and so
    /// is a numeric 0: dropping that would silently zero a parameter.
    #[test]
    fn w1_6_every_spelling_of_a_sentinel_is_a_sentinel() {
        for value in [
            "NULL", "NONE", "null", "none", "Null", "  NULL  ", "", "   ",
        ] {
            assert!(
                is_sentinel(&Attribute::String(value.into())),
                "{value:?} must be a sentinel"
            );
        }
        for value in ["nullify", "NULL_VALUE", "none.swc", "0", "m1.swc"] {
            assert!(
                !is_sentinel(&Attribute::String(value.into())),
                "{value:?} is a real value"
            );
        }
        assert!(
            !is_sentinel(&Attribute::Float(0.0)),
            "a numeric 0 is a value"
        );
    }

    /// W1.6: dropping sentinels counts per column and keeps everything else.
    ///
    /// The count is the data behind the warning, which prints one line per column
    /// rather than one per row: a sentinel is a property of the column, and 500
    /// identical warnings teach nothing about the 501st row.
    #[test]
    fn w1_6_sentinels_are_dropped_and_counted_per_column() {
        let mut dropped: Map<Box<str>, usize> = Map::new();
        for id in 1..=3 {
            let mut node = node_type(&format!("{id} cells biophysical hh.oc NONE"));
            node.clean_up(&mut dropped);
            assert!(
                !node.attributes().contains_key("morphology"),
                "the sentinel of row {id} must be gone"
            );
        }
        let good = node_type("4 cells biophysical hh.oc m4.swc");
        assert!(good.attributes().contains_key("morphology"));

        assert_eq!(dropped.len(), 1, "one column carried sentinels");
        assert_eq!(dropped["morphology"], 3, "the count is the row count");
    }

    /// W1.6: a real value in the same row survives the sweep.
    #[test]
    fn w1_6_clean_up_keeps_the_values_that_are_not_sentinels() {
        let mut node = node_type("7 cells biophysical hh.oc m7.swc");
        let mut dropped: Map<Box<str>, usize> = Map::new();
        node.clean_up(&mut dropped);
        assert!(
            matches!(
                node.attributes().get("morphology"),
                Some(Attribute::String(s)) if s == "m7.swc"
            ),
            "a real morphology must survive: {:?}",
            node.attributes()
        );
        assert!(
            dropped.is_empty(),
            "nothing was dropped, so nothing is reported"
        );
    }

    // -- W1.8: edge placement -------------------------------------------------

    /// W1.8: a group that carries everything is not reported.
    #[test]
    fn w1_8_a_complete_group_reports_nothing_missing() {
        let ty = edge_type(0, &[]);
        let group = everything(3);
        assert!(missing_edge_values(Some(&group), &ty, 2).is_empty());
    }

    /// W1.8: missing coordinates are one deficit naming the datasets that are
    /// absent, not three lines about one edge.
    ///
    /// A synapse position needs all three coordinates, so the three are collected
    /// into one deficit — and one that lists only what is missing.
    #[test]
    fn w1_8_missing_coordinates_are_one_deficit_naming_the_absent_columns() {
        let ty = edge_type(0, &[]);
        let group = edge_group(0, &[("xcoords", 2), ("syn_weight", 2), ("delay", 2)]);
        let missing = missing_edge_values(Some(&group), &ty, 1);
        assert_eq!(missing.len(), 1, "one deficit: {missing:?}");
        let (what, why) = &missing[0];
        assert_eq!(*what, "synapse position");
        assert!(why.contains("afferent_section_ycoords"), "{why}");
        assert!(why.contains("afferent_section_zcoords"), "{why}");
        assert!(
            !why.contains("afferent_section_xcoords"),
            "xcoords is present, so it must not be listed: {why}"
        );
    }

    /// W1.8: an edge-type column stands in for an absent group dataset, but a
    /// column of sentinels does not.
    ///
    /// The column is how SONATA says "one value for this edge type"; a column
    /// full of `NULL` (W1.6) says nothing, and counting it as a value would put
    /// the synapse at an address made of text.
    #[test]
    fn w1_8_a_type_column_stands_in_and_a_sentinel_column_does_not() {
        let group = edge_group(
            0,
            &[("xcoords", 2), ("ycoords", 2), ("zcoords", 2), ("delay", 2)],
        );
        let with_column = edge_type(0, &[("syn_weight", Attribute::Float(0.4))]);
        assert!(missing_edge_values(Some(&group), &with_column, 1).is_empty());

        let sentinel_column = edge_type(1, &[("syn_weight", Attribute::String("NONE".into()))]);
        let missing = missing_edge_values(Some(&group), &sentinel_column, 1);
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0].0, "synaptic weight");
        assert!(missing[0].1.contains("edge types file"), "{}", missing[0].1);
    }

    /// W1.8: a dataset that runs out names the index it runs out at.
    ///
    /// This is the difference between "the group has 2 rows but the population
    /// indexes 5" and the old bare index panic.
    #[test]
    fn w1_8_a_dataset_that_runs_out_names_the_index() {
        let ty = edge_type(0, &[]);
        // Every dataset is present, and each is shorter than the largest
        // edge_group_index the population's edges reach.
        let group = everything(2);
        let missing = missing_edge_values(Some(&group), &ty, 5);
        let delay = missing
            .iter()
            .find(|(what, _)| *what == "conduction delay")
            .unwrap_or_else(|| panic!("a too-short delay must be reported: {missing:?}"));
        assert!(delay.1.contains("2 entries"), "{}", delay.1);
        assert!(delay.1.contains("index 5"), "{}", delay.1);
    }

    /// W1.8: the report is once per population, counts the edges, and says how to
    /// fix it.
    ///
    /// The deficit itself is fatal: without position, weight and delay cantata
    /// would build a network whose connections sit elsewhere than the model puts
    /// them, or are absent. What changed is the granularity — the message used to
    /// come from the first offending edge inside `reify_edges`, so a population
    /// missing a whole column read as one bad edge.
    #[test]
    fn w1_8_the_report_is_once_per_population_and_counts_the_edges() {
        let ty = edge_type(0, &[]);
        let broken = edge_population(
            "thin",
            &[(0, 0, 0), (0, 0, 1), (0, 0, 2)],
            vec![edge_group(0, &[("syn_weight", 3), ("delay", 3)])],
        );
        let also_broken = edge_population("absent_group", &[(0, 7, 0)], vec![everything(1)]);
        let err = check_edge_placement(&[broken, also_broken], &[ty])
            .expect_err("neither population can place its synapses");
        let msg = err.to_string();
        assert_eq!(
            msg.matches("\nedge population ").count(),
            2,
            "one report per population, not per edge:\n{msg}"
        );
        assert!(msg.contains("thin"), "{msg}");
        assert!(msg.contains("absent_group"), "{msg}");
        assert!(msg.contains("for 3 edges"), "must count the edges:\n{msg}");
        assert!(
            msg.contains("no edge group 7"),
            "a dangling group id must be named:\n{msg}"
        );
        assert!(
            msg.contains("edge types file") && msg.contains("/edges/"),
            "must say where the values can go:\n{msg}"
        );
    }

    /// W1.8: a population that can place its synapses is silent.
    #[test]
    fn w1_8_a_translatable_population_is_silent() {
        let ty = edge_type(0, &[]);
        let pop = edge_population("local", &[(0, 0, 0), (0, 0, 1)], vec![everything(2)]);
        check_edge_placement(&[pop], &[ty]).expect("a complete population must build");
    }

    // -- W1.9: spike threshold ------------------------------------------------

    /// W1.9: the command line wins, then the config, then the documented default.
    ///
    /// The bundle stores one concrete number because Arbor needs it to place a
    /// `threshold_detector`, so "the simulator chooses" is not available at build
    /// time; the fallback is therefore explicit, attributed, and overridable.
    #[test]
    fn w1_9_the_command_line_wins_then_the_config_then_the_default() {
        use ThresholdSource::*;
        let cases = [
            (Some(-20.0), Some(-15.0), -20.0, Cli),
            (Some(-40.0), None, -40.0, Cli),
            (None, Some(-33.5), -33.5, Config),
            (None, None, DEFAULT_SPIKE_THRESHOLD_MV, Default),
        ];
        for (cli, config, want, from) in cases {
            let (got, got_from) = spike_threshold(cli, config);
            assert_eq!(
                (got, got_from),
                (want, from),
                "cli={cli:?} config={config:?}"
            );
        }
    }

    /// W1.9: the default is the corpus value, not an invented one.
    ///
    /// Every one of the 45 configs in the two upstream example sets that *does*
    /// set `run.spike_threshold` sets -15 mV; the 20 that omit it inherit Arbor's
    /// own documented default.
    #[test]
    fn w1_9_the_default_is_the_corpus_value() {
        assert_eq!(DEFAULT_SPIKE_THRESHOLD_MV, -15.0);
    }

    // -- W1.7: a report variable names its probe, or the build refuses --------------

    /// A section list, as `raw::Report` hands it over.
    fn secs(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_string()).collect()
    }

    /// The probe one report decides to, with the corpus' own module name. The report key
    /// and module reach a user through the context the caller adds, not this message.
    fn probe_for(variable: &str, sections: &[&str]) -> Result<Probe> {
        parse_probe(variable, "membrane_report", &secs(sections))
    }

    /// The same, with the module spelled out — for the one module the lookup consults.
    fn probe_in(module: &str, variable: &str, sections: &[&str]) -> Result<Probe> {
        parse_probe(variable, module, &secs(sections))
    }

    /// What a probe samples, as one comparable string. Matching every variant is the
    /// point: a new kind of probe has to be accounted for here too.
    fn probe_shape(probe: &Probe) -> String {
        match probe {
            Probe::CableVoltage(ls) => format!("voltage:{}", ls.join("+")),
            Probe::CableIntConc(variable, ls) => format!("internal[{variable}]:{}", ls.join("+")),
            Probe::CableExtConc(variable, ls) => format!("external[{variable}]:{}", ls.join("+")),
            Probe::Lif => "voltage:whole-cell".to_string(),
        }
    }

    /// W1.7: `v` and `V_m` are one quantity in two vocabularies. 17 of the corpus' 71
    /// named report entries spell `V_m`, and each one used to reach the runner as a
    /// `CableState` — which the runner printed `[UNSUPPORTED]` over and then skipped, so
    /// those reports wrote nothing at all.
    #[test]
    fn w1_7_v_and_v_m_are_both_the_membrane_voltage() {
        for spelling in ["v", "V_m"] {
            let probe = probe_for(spelling, &["soma"]).expect("both spellings translate");
            assert_eq!(
                probe_shape(&probe),
                "voltage:soma",
                "{spelling} must probe the membrane voltage"
            );
            assert_eq!(
                probe_shape(&probe_for(spelling, &["apic_0", "apic_1"]).unwrap()),
                "voltage:apic_0+apic_1",
                "{spelling} must keep every section the report names"
            );
        }
    }

    /// W1.7: the six ion names, and the side each one means. `cai` was the only case the
    /// old suffix rule got right, and it got it by accident. The SONATA spelling travels
    /// to the runner — `cai` and `cao` must not share an output file — where the ion is
    /// looked up for Arbor.
    #[test]
    fn w1_7_the_named_ions_are_concentration_probes_per_side() {
        for (spelling, shape) in [
            ("cai", "internal[cai]:soma"),
            ("nai", "internal[nai]:soma"),
            ("ki", "internal[ki]:soma"),
            ("cao", "external[cao]:soma"),
            ("nao", "external[nao]:soma"),
            ("ko", "external[ko]:soma"),
        ] {
            let probe = probe_for(spelling, &["soma"]).expect("every named ion translates");
            assert_eq!(
                probe_shape(&probe),
                shape,
                "{spelling} means the wrong thing"
            );
        }
    }

    /// W1.7: a concentration lives in a compartment, so it needs a section list to say
    /// which one. Voltage survives the omission as a whole-cell probe.
    #[test]
    fn w1_7_a_concentration_with_no_sections_names_the_missing_key() {
        let msg = probe_for("cai", &[])
            .expect_err("no sections, no concentration probe")
            .to_string();
        assert!(msg.contains("sections"), "{msg}");
        assert!(msg.contains("internal"), "{msg} must say which side");
        assert!(msg.contains("cai"), "{msg} must name the variable");
        assert_eq!(
            probe_shape(&probe_for("V_m", &[]).expect("voltage needs no section list")),
            "voltage:whole-cell"
        );
    }

    /// W1.7: anything else is refused with the allowed list and the way out. The refused
    /// set is the corpus' own leftovers — `i_membrane`, `vext`, `e_extracellular`, `m`,
    /// `tau1`, `tau_FDR`, 13 report entries — none of which is a quantity cantata can
    /// probe yet, and all of which used to be dropped after one line on stderr.
    #[test]
    fn w1_7_anything_else_is_refused_with_the_allowed_list() {
        for variable in [
            "i_membrane",
            "vext",
            "e_extracellular",
            "m",
            "tau1",
            "tau_FDR",
            "",
            "CAI",
            "V_M",
        ] {
            let msg = probe_for(variable, &["soma"])
                .expect_err("an unlisted variable must not build a probe")
                .to_string();
            for spelling in ["v", "V_m", "cai", "nai", "ki", "cao", "nao", "ko"] {
                assert!(msg.contains(spelling), "{msg} omits the allowed {spelling}");
            }
            if !variable.is_empty() {
                assert!(msg.contains(variable), "{msg} must name what it refused");
            }
            assert!(
                msg.contains("\"enabled\": false"),
                "{msg} must offer the config-side way out"
            );
        }
    }

    /// W1.7: the last letter means nothing. These are the names the old rule took for
    /// concentrations, and `i_membrane` — a current whose spelling reads like an internal
    /// ion to nobody, and which the old rule left as a skipped probe either way.
    #[test]
    fn w1_7_no_probe_kind_is_guessed_from_a_suffix() {
        for variable in ["mai", "naii", "caio", "vo", "qo", "i", "o"] {
            assert!(
                probe_for(variable, &["soma"]).is_err(),
                "{variable} is not in the table, whatever it ends with"
            );
        }
        assert!(probe_for("i_membrane", &["soma"]).is_err());
    }

    /// W1.7: `module: extracellular` asks for the field outside the cell, so `v` under it is
    /// the extracellular potential wearing the membrane voltage's name. The corpus has 5
    /// such reports (bmtk's `ecp`), and the variable-name lookup alone would have turned
    /// every one into a membrane-voltage probe — a number under the wrong label, which is
    /// the failure this item exists to remove.
    #[test]
    fn w1_7_extracellular_reports_are_refused_whatever_they_name() {
        for (module, variable) in [
            ("extracellular", "v"),
            ("extracellular", "V_m"),
            ("Extracellular", "cai"),
        ] {
            let err = probe_in(module, variable, &["soma"]).expect_err("no variable survives");
            let msg = format!("{err:#}");
            assert!(msg.contains("field outside the cell"), "{msg}");
            assert!(
                msg.contains("extracellular potential"),
                "{msg} must say why the name misleads"
            );
            assert!(
                msg.contains("\"enabled\": false"),
                "{msg} must offer the way out"
            );
        }
        // The same variable under a module that is not the extracellular field still does.
        assert_eq!(
            probe_shape(&probe_for("v", &["soma"]).expect("module-independent")),
            "voltage:soma"
        );
    }

    /// W1.7: a whole-cell probe is legal only on cells with no compartments — and in the
    /// corpus it usually is. 8 of the 9 voltage reports that name no `sections` (bmtk's
    /// `point_120cells`, `point_iclamp`) target a `point_neuron` population, so `gen.rs`
    /// writing no location for them is right, not a gap. The ninth points at a virtual
    /// population, and a cable cell in such a set used to reach Arbor as `(region "None")`;
    /// this check refuses both.
    #[test]
    fn w1_7_a_whole_cell_probe_needs_cells_with_no_compartments() {
        let lif = [(1, KIND_LIF, "cortex"), (2, KIND_LIF, "cortex")];
        check_probe_matches_cells(&Probe::Lif, &lif).expect("LIF cells, whole-cell probe");
        let mixed = [(1, KIND_LIF, "cortex"), (7, KIND_CABLE, "biophys_cells")];
        let err = check_probe_matches_cells(&Probe::Lif, &mixed)
            .expect_err("one cable cell makes the whole-cell probe ambiguous");
        let msg = format!("{err:#}");
        assert!(msg.contains("population \"biophys_cells\""), "{msg}");
        assert!(msg.contains("a cable cell"), "{msg} must name the kind");
        assert!(msg.contains("1 of the 2 cells"), "{msg} must count: {msg}");
        assert!(
            msg.contains("gid 7"),
            "{msg} must name a cell to go and look at"
        );
        assert!(
            msg.contains("\"sections\": [\"soma\"]"),
            "{msg} must give the fix for a cable cell"
        );
    }

    /// W1.7: the other direction, which the runner used to absorb in silence — the section
    /// list on a compartment-less cell was dropped while the report went out as if it had
    /// been sampled. A spike source cannot be probed either way, so it is explained apart.
    #[test]
    fn w1_7_a_section_probe_needs_cable_cells() {
        let cable = Probe::CableVoltage(secs(&["soma"]));
        check_probe_matches_cells(&cable, &[(3, KIND_CABLE, "biophys_cells")])
            .expect("cable cells, cable probe");
        let err = check_probe_matches_cells(
            &Probe::CableIntConc("cai".to_string(), secs(&["soma"])),
            &[
                (4, KIND_LIF, "cortex"),
                (5, KIND_LIF, "cortex"),
                (9, KIND_SOURCE, "external"),
            ],
        )
        .expect_err("neither a LIF cell nor a spike source has a soma");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("3 of the 3 cells"),
            "{msg} must count all of them: {msg}"
        );
        assert!(
            msg.contains("population \"cortex\": 2 of its cells are LIF cells, e.g. gid 4"),
            "{msg} must group per population and agree in number: {msg}"
        );
        assert!(msg.contains("population \"external\""), "{msg}");
        assert!(
            msg.contains("a LIF cell has no compartments"),
            "{msg} must give the LIF way out"
        );
        assert!(
            msg.contains("spike source"),
            "{msg} must say a virtual node has nothing to probe"
        );
    }

    /// W1.18: a clamp on a cell with no compartments was written into the chunk and
    /// never read back, so the stimulus disappeared without a word. Both other kinds are
    /// named, counted, and given the one fix that exists here: narrow the node set.
    #[test]
    fn w1_18_a_clamp_needs_cable_cells() {
        check_clamp_targets_cells("soma_stim", &[(1, KIND_CABLE, "biophys_cells")])
            .expect("a cable cell takes a clamp");

        let err = check_clamp_targets_cells(
            "soma_stim",
            &[
                (0, KIND_CABLE, "biophys_cells"),
                (4, KIND_LIF, "point_cells"),
                (9, KIND_SOURCE, "external"),
            ],
        )
        .expect_err("a LIF cell and a spike source have no compartment to inject into");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("current clamp \"soma_stim\""),
            "{msg} must name the input"
        );
        assert!(
            msg.contains("2 of the 3 cells its node set resolves to"),
            "{msg} must count the offenders: {msg}"
        );
        assert!(
            msg.contains("population \"point_cells\": 1 of its cells is a LIF cell, e.g. gid 4"),
            "{msg} must group per population and name a gid: {msg}"
        );
        assert!(
            msg.contains("population \"external\": 1 of its cells is a spike source"),
            "{msg} must name the spike source too: {msg}"
        );
        assert!(
            msg.contains("an i_clamp cannot reach it"),
            "{msg} must say why the LIF cell cannot take it"
        );
        assert!(
            msg.contains("Or narrow the input's `node_set` to cable cells."),
            "{msg} must give the way out"
        );
    }

    // ---- W1.11 --------------------------------------------------------------------
    //
    // A population whose `node_id` is absent gets identity ids; one that declares the
    // name in a shape that will not open as a dataset gets them too, but only after
    // saying so (the ruling), and one that opens and then fails to convert is fatal.
    // Fixture shape is the smallest thing `NodeList::new` accepts: a space-delimited
    // type table naming a `virtual` model type, which needs no `model_template`, and a
    // single `/nodes/<pop>` group.

    enum NodeIdFixture {
        Present,
        Absent,
        NotADataset,
        WrongType,
    }

    /// The two files a `NodeList::new` call needs, with `node_id` written, omitted,
    /// mis-declared or written in the wrong dtype.
    fn nodes_fixture(dir: &std::path::Path, pop: &str, kind: NodeIdFixture) -> crate::raw::Nodes {
        let types = dir.join("nodes_types.csv");
        std::fs::write(
            &types,
            "node_type_id pop_name model_type\n0 biocell virtual\n",
        )
        .expect("writing node types");

        let instances = dir.join("nodes.h5");
        let file = hdf5::File::create(&instances).expect("creating nodes file");
        let population = file
            .create_group("nodes")
            .expect("nodes group")
            .create_group(pop)
            .expect("population group");
        for (name, ids) in [
            ("node_type_id", [0u32, 0, 0]),
            ("node_group_id", [0u32, 0, 0]),
            ("node_group_index", [0u32, 1, 2]),
        ] {
            population
                .new_dataset::<u32>()
                .shape([3])
                .create(name)
                .expect("id dataset")
                .write(&ids)
                .expect("writing ids");
        }
        match kind {
            NodeIdFixture::Present => {
                population
                    .new_dataset::<u64>()
                    .shape([3])
                    .create("node_id")
                    .expect("node_id dataset")
                    .write(&[7u64, 8, 9])
                    .expect("writing node_id");
            }
            NodeIdFixture::Absent => {}
            // Declared, but not a dataset: the shape the ruling reads as absence.
            NodeIdFixture::NotADataset => {
                population
                    .create_group("node_id")
                    .expect("node_id as group");
            }
            // Opens as a dataset, then refuses to convert: a read failure, not absence.
            NodeIdFixture::WrongType => {
                population
                    .new_dataset::<f64>()
                    .shape([3])
                    .create("node_id")
                    .expect("float node_id")
                    .write(&[1.0f64, 2.0, 3.0])
                    .expect("writing float node_id");
            }
        };
        crate::raw::Nodes {
            nodes: instances.to_string_lossy().into_owned(),
            types: types.to_string_lossy().into_owned(),
        }
    }

    /// What `tracing` emits while `f` runs on this thread, as text.
    fn captured_warnings<T>(f: impl FnOnce() -> T) -> (T, String) {
        use std::io::Write;
        use std::sync::Mutex;
        static CAP: Mutex<Vec<u8>> = Mutex::new(Vec::new());
        struct Sink;
        struct SinkWriter;
        impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Sink {
            type Writer = SinkWriter;
            fn make_writer(&'a self) -> SinkWriter {
                SinkWriter
            }
        }
        impl Write for SinkWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                CAP.lock().expect("cap lock").extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        CAP.lock().expect("cap lock").clear();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(Sink)
            .with_ansi(false)
            .finish();
        let out = tracing::subscriber::with_default(subscriber, f);
        let text = String::from_utf8_lossy(&CAP.lock().expect("cap lock")).into_owned();
        (out, text)
    }

    /// A name that is not there at all still gets identity ids — that is the half of the
    /// ruling that was always intended. It warns too, because the ruling leaves absence
    /// and unreadability as one branch: separating them needs the existence probe that
    /// was rejected. Acceptable because a file without `node_id` is rare in the corpus
    /// (all 156 node populations carry it), so this is not a warning every run prints.
    #[test]
    fn w1_11_an_absent_node_id_falls_back_to_identity_ids_and_warns() {
        let tmp = crate::tmp::TmpDir::new("w1_11_absent").expect("tmpdir");
        let nodes = nodes_fixture(&tmp.0, "biocell", NodeIdFixture::Absent);
        let (list, warns) = captured_warnings(|| NodeList::new(&nodes));
        let ids = &list.expect("an absent node_id must not fail").populations[0].node_ids;
        assert_eq!(ids, &vec![0u32, 1, 2], "identity ids");
        assert!(
            warns.contains("WARN") && warns.contains("biocell"),
            "absence warns, since it is the same branch as unreadable: {warns}"
        );
    }

    /// The half the ruling buys with a warning: the name is declared and will not open
    /// as a dataset, so the build proceeds on invented ids — and has to say it did,
    /// naming the population. Without that sentence this is a silent fabrication.
    #[test]
    fn w1_11_a_declared_node_id_that_will_not_open_falls_back_with_a_warning() {
        let tmp = crate::tmp::TmpDir::new("w1_11_declared").expect("tmpdir");
        let nodes = nodes_fixture(&tmp.0, "biocell", NodeIdFixture::NotADataset);
        let (list, warns) = captured_warnings(|| NodeList::new(&nodes));
        let ids = &list
            .expect("a declared but unreadable node_id must not fail")
            .populations[0]
            .node_ids;
        assert_eq!(ids, &vec![0u32, 1, 2], "identity ids after the warning");
        assert!(
            warns.contains("WARN") && warns.contains("biocell"),
            "the fallback must warn, naming the population: {warns}"
        );
    }

    /// A `node_id` that opens and then cannot be converted is not an absence: it is a
    /// read failure, it stays fatal, and the message names the population data.
    #[test]
    fn w1_11_a_node_id_that_cannot_be_converted_is_fatal_and_names_the_population() {
        let tmp = crate::tmp::TmpDir::new("w1_11_dtype").expect("tmpdir");
        let nodes = nodes_fixture(&tmp.0, "biocell", NodeIdFixture::WrongType);
        let err = NodeList::new(&nodes).expect_err("a wrong dtype must not fall back");
        let msg = format!("{err:#}");
        assert!(msg.contains("biocell"), "must name the population: {msg}");
        assert!(msg.contains("node id"), "must name what failed: {msg}");
    }

    /// The control for both fallbacks: a present `node_id` is used as written, so the
    /// two above cannot be passing because ids are always invented.
    #[test]
    fn w1_11_a_present_node_id_is_used_rather_than_identity() {
        let tmp = crate::tmp::TmpDir::new("w1_11_present").expect("tmpdir");
        let nodes = nodes_fixture(&tmp.0, "biocell", NodeIdFixture::Present);
        let list = NodeList::new(&nodes).expect("present node_id");
        assert_eq!(list.populations[0].node_ids, vec![7u32, 8, 9]);
    }
    // ---- end W1.11 ----------------------------------------------------------------
}
