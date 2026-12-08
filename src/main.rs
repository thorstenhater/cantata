use anyhow::bail;
use cantata::{
    err::{Context, Result, anyhow},
    fit::Fit,
    r#gen::{
        self as r#gen, ADDRESSING, BUNDLE_FORMAT, Bundle, BundleHeader, DEFAULT_SET, SPIKE_DIR,
        SimChunk,
    },
    nml, raw,
    sim::{self, Simulation},
    sup::{Components, find_component, resolve_manifest},
};
use clap::{self, Parser, Subcommand};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use tracing::{Level, event, info_span, span};

const DEFAULT_CHUNK_SIZE: usize = 100;

#[derive(Parser)]
// Name and version come from Cargo.toml so that `cantata --version` cannot
// drift from the package it was built from.
#[clap(
    name = env!("CARGO_PKG_NAME"),
    version = env!("CARGO_PKG_VERSION"),
    author = "t.hater@fz-juelich.de"
)]
struct Cli {
    #[clap(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Convert a SONATA simulation config into an Arbor bundle.
    Build {
        from: String,
        to: String,
        #[arg(long)]
        overwrite_output: bool,
        #[arg(short, long, default_value_t=DEFAULT_CHUNK_SIZE)]
        chunk_size: usize,
        /// Do not ingest the config's spike inputs; the bundle gets no default
        /// spike set. Add one later with `cantata spikes`.
        #[arg(long)]
        no_spikes: bool,
        #[arg(
            long,
            value_name = "mV",
            help = format!(
                "Spike-detection threshold in mV, overriding the config's run.spike_threshold. \
                 Without either, the build uses the documented default of {} mV and says so.",
                sim::DEFAULT_SPIKE_THRESHOLD_MV
            )
        )]
        spike_threshold: Option<f64>,
    },
    /// Export the spike inputs of a config into an existing bundle as a named
    /// spike set. Reads no model data, so this is the cheap step of a sweep.
    Spikes {
        /// SONATA simulation config providing the spike inputs
        from: String,
        /// bundle directory created by `cantata build`
        bundle: String,
        /// name of the spike set to write
        #[arg(short, long, default_value = DEFAULT_SET)]
        set: String,
        /// Use PATH as the input_file of spike input NAME, overriding the
        /// config. Repeatable; lets a trial sweep swap spike files without
        /// editing configs. Relative paths resolve against the config's dir.
        #[arg(long = "input", value_name = "NAME=PATH")]
        input: Vec<String>,
    },
    Run {
        from: String,
        #[arg(short, long)]
        to: Option<String>,
        #[arg(long)]
        overwrite_output: bool,
        #[arg(short, long, default_value_t=DEFAULT_CHUNK_SIZE)]
        chunk_size: usize,
        /// Spike-detection threshold in mV for the build this runs; see
        /// `build --spike-threshold`.
        #[arg(long, value_name = "mV")]
        spike_threshold: Option<f64>,
    },
}

impl Cmd {
    /// The `--chunk-size` of the commands that take one; `spikes` uses the
    /// chunk size recorded in the bundle instead.
    fn chunk_size(&self) -> Option<usize> {
        match self {
            Cmd::Build { chunk_size, .. } | Cmd::Run { chunk_size, .. } => Some(*chunk_size),
            Cmd::Spikes { .. } => None,
        }
    }
}

/// Write the spike inputs of a config into a bundle as one complete set.
///
/// Everything but the spike files comes from the bundle (`addressing`, `kinds`),
/// so no model HDF5 is opened here — `build` and `cantata spikes` share this
/// exact path.
#[allow(clippy::too_many_arguments)]
fn export_spikes(
    inputs: &mut raw::Inputs,
    components: &Components,
    spike_dir: &Path,
    addressing: &r#gen::Addressing,
    kinds: &[u32],
    size: usize,
    chunk_size: usize,
    set: &str,
    overrides: &[String],
) -> Result<()> {
    apply_input_overrides(inputs, components, overrides)?;
    let spikes = sim::read_sonata_spikes(components, inputs)
        .with_context(|| format!("Reading spike inputs for set {set}"))?;
    let gids = r#gen::spike_gids(addressing, kinds, &spikes)
        .with_context(|| format!("Mapping spike set {set} onto the bundle's gids"))?;
    let entry = r#gen::write_spike_set(
        spike_dir,
        set,
        size,
        chunk_size,
        &gids,
        &spikes.source_files,
    )
    .with_context(|| format!("Writing spike set {set}"))?;
    let manifest = r#gen::write_manifest(spike_dir, entry)?;
    let e = &manifest.sets[set];
    event!(name: "Spikes", Level::INFO,
           "set {set}: {} spikes for {} source cells in {} of {} chunk files ({} cells, chunk size {})",
           e.total_spikes,
           gids.len(),
           e.chunks,
           size.div_ceil(chunk_size),
           size,
           chunk_size);
    Ok(())
}

/// Replace the `input_file` of named spike inputs, see `--input`.
fn apply_input_overrides(
    inputs: &mut raw::Inputs,
    components: &Components,
    overrides: &[String],
) -> Result<()> {
    for o in overrides {
        let (name, path) = o
            .split_once('=')
            .ok_or_else(|| anyhow!("--input expects NAME=PATH, got {o:?}"))?;
        let mut path = path.to_string();
        // A relative path means what it means in a config: next to the config.
        if let Some(base) = components.get("base_dir") {
            resolve_manifest(&mut path, &Default::default(), Path::new(base))
                .with_context(|| format!("Resolving override {name}={path}"))?;
        }
        match inputs.get_mut(name) {
            None => bail!(
                "No input named {name:?} in this config; inputs are {:?}",
                inputs.keys().collect::<Vec<_>>()
            ),
            // Reachable when the config switched the input off, since a disabled
            // untranslatable input is allowed through the check.
            Some(raw::InputEntry::Unknown(other)) => bail!(
                "Input {name:?} has input_type {:?}, which cantata cannot read; --input replaces \
                 spike inputs only.",
                other.input_type
            ),
            Some(raw::InputEntry::Known(raw::Input::Spikes { input_file, .. })) => {
                *input_file = vec![path]
            }
            Some(other) => bail!(
                "Input {name:?} is not a spike input (its input_type is {:?}); --input replaces \
                 spike inputs only.",
                other.input_type()
            ),
        }
    }
    Ok(())
}

fn build(
    from: &str,
    to: &str,
    overwrite_output: bool,
    chunk_size: usize,
    no_spikes: bool,
    spike_threshold: Option<f64>,
) -> Result<()> {
    span!(Level::INFO, "Building {from} -> {to}");
    let mut raw =
        raw::Simulation::from_file(from).with_context(|| format!("Parsing simulation {from}"))?;

    // an explicit `--spike-threshold` overrides the config's if neither exists
    // Simulation::new applies the documented default.
    let (threshold, threshold_from) =
        sim::spike_threshold(spike_threshold, raw.run.spike_threshold);
    if threshold_from == sim::ThresholdSource::Cli {
        event!(name: "Threshold", Level::INFO,
        "spike threshold = {threshold} mV from --spike-threshold{}",
        match raw.run.spike_threshold {
            Some(v) => format!(", overriding the config's {v} mV"),
            None => " (the config sets none)".to_string(),
        });
        raw.run.spike_threshold = Some(threshold);
    }

    let sim = Simulation::new(&raw).with_context(|| format!("Extracting simulation {from}"))?;

    let tmp = cantata::tmp::TmpDir::new(to)?;

    // Create all required directories
    let out = tmp.0.clone();
    let dat = out.join("dat");
    std::fs::create_dir_all(&dat).with_context(|| format!("Creating output dir {dat:?}"))?;

    let kinds = sim.kinds()?;
    let bundle = Bundle::new(
        &sim,
        chunk_size,
        if no_spikes { "" } else { DEFAULT_SET },
        kinds.clone(),
    );
    r#gen::write_cbor(&dat.join("sim.cbor"), &bundle).with_context(|| "Generating header data")?;

    let chunks = info_span!("Creating chunks");
    (0..sim.size.div_ceil(chunk_size))
        .into_par_iter()
        .map(|idx| {
            let _guard = chunks.enter();
            event!(name: "Chunk", Level::INFO, "chunk={idx:6}");

            let mut chunk = SimChunk::new(&sim, idx * chunk_size, chunk_size)
                .with_context(|| format!("Generating model chunk {idx}"))?;

            let mrf = out.join("mrf");
            std::fs::create_dir_all(&mrf)
                .with_context(|| format!("Creating output dir {mrf:?}"))?;
            for name in &chunk.morphology {
                let src = find_component(name, &raw.components)
                    .with_context(|| format!("Searching morphology {name:?}"))?;
                std::fs::copy(&src, mrf.join(name))
                    .with_context(|| format!("Copying {src:?} to {:?}", mrf.join(name)))?;
            }

            let acc = out.join("acc");
            std::fs::create_dir_all(&acc)
                .with_context(|| format!("Creating output dir {acc:?}"))?;
            for fit in chunk.decoration.iter_mut() {
                let src = find_component(fit, &raw.components)
                    .with_context(|| format!("Searching raw fit {fit:?}"))?;
                let fnm = fit
                    .rsplit_once('.')
                    .ok_or_else(|| anyhow!("Expected JSON suffix, got {}", fit))?
                    .0;
                let tgt = acc.join(format!("{fnm}.acc"));
                match src.extension().and_then(|s| s.to_str()) {
                    Some("json") => {
                        let inp = Fit::from_file(&src)
                            .with_context(|| format!("Extracting fit {src:?}"))?
                            .decor()
                            .with_context(|| format!("Building decor for fit {src:?}"))?
                            .to_acc()
                            .with_context(|| format!("Converting fit {src:?} to acc"))?;
                        std::fs::write(&tgt, inp).with_context(|| format!("Writing {tgt:?}"))?;
                    }
                    Some("nml") => {
                        let data = find_component(fit, &sim.components)
                            .with_context(|| format!("Searching raw fit {fit:?}"))?;
                        std::fs::write(&tgt, nml::mk_acc(&data)?)
                            .with_context(|| format!("Writing {tgt:?}"))?;
                    }
                    Some(e) => anyhow::bail!("Unknown fit type {e}"),
                    None => anyhow::bail!("Unspecified fit type."),
                }
                *fit = format!("{fnm}.acc");
            }

            let path = dat.join(format!("chunk-{idx}.cbor"));
            r#gen::write_cbor(&path, &chunk).with_context(|| format!("Writing {path:?}"))?;

            std::fs::create_dir_all(out.join("out"))
                .with_context(|| format!("Creating output dir {:?}", out.join("out")))?;
            Ok(())
        })
        .collect::<Result<Vec<_>>>()?;

    // The gid layout, so that `cantata spikes` can map (population, node_id) to
    // gids without re-parsing any model HDF5.
    let addressing = r#gen::Addressing::new(&sim)?;
    addressing.save(&dat.join(ADDRESSING))?;

    let spike_dir = dat.join(SPIKE_DIR);
    if no_spikes {
        // No default set: a run over this bundle has silent source cells until
        // `cantata spikes` provides one.
        r#gen::write_empty_manifest(&spike_dir)?;
        event!(name: "Spikes", Level::INFO, "Skipping spike inputs (--no-spikes).");
    } else {
        let mut inputs = raw.inputs;
        export_spikes(
            &mut inputs,
            &raw.components,
            &spike_dir,
            &addressing,
            &kinds,
            sim.size,
            chunk_size,
            DEFAULT_SET,
            &[],
        )?;
    }

    std::fs::write(out.join("main.py"), include_str!("../data/main.py"))
        .with_context(|| format!("Copying simulation file {:?}", out.join("main.py")))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ =
            std::fs::set_permissions(out.join("main.py"), std::fs::Permissions::from_mode(0o755));
    }

    if overwrite_output && std::fs::exists(to)? {
        std::fs::remove_dir_all(to)?;
    }
    std::fs::rename(&tmp.0, to)
        .with_context(|| format!("Moving output {:?} to final destination {to}", tmp.0))?;

    Ok(())
}

fn spikes(from: &str, bundle: &str, set: &str, overrides: &[String]) -> Result<()> {
    r#gen::check_set_name(set)?;
    let raw =
        raw::Simulation::from_file(from).with_context(|| format!("Parsing simulation {from}"))?;

    // Everything we know about the bundle comes from its own metadata; the
    // model itself is not looked at.
    let dat = PathBuf::from_str(bundle)
        .map_err(anyhow::Error::from)
        .with_context(|| format!("Resolving bundle dir {bundle}"))?
        .join("dat");
    let sim_cbor = dat.join("sim.cbor");
    let header: BundleHeader = r#gen::read_cbor(&sim_cbor)
        .with_context(|| format!("Reading bundle {sim_cbor:?}; is {bundle} a bundle dir?"))?;
    if header.format < BUNDLE_FORMAT {
        bail!(
            "{bundle} is bundle format {}, this cantata writes format {BUNDLE_FORMAT} and needs \
             at least that for spike sets; rebuild it.",
            header.format
        );
    }
    if header.kinds.len() != header.size {
        bail!(
            "{sim_cbor:?} is inconsistent: {} kind entries for {} cells.",
            header.kinds.len(),
            header.size
        );
    }
    let addressing = r#gen::Addressing::load(&dat.join(ADDRESSING)).with_context(|| {
        format!(
            "{bundle} carries no {ADDRESSING}; it was built by a cantata without spike-set \
             support. Rebuild it."
        )
    })?;

    let mut inputs = raw.inputs;
    export_spikes(
        &mut inputs,
        &raw.components,
        &dat.join(header.spike_chunk_dir.as_deref().unwrap_or(SPIKE_DIR)),
        &addressing,
        &header.kinds,
        header.size,
        header.chunk_size,
        set,
        overrides,
    )
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .pretty()
        .with_thread_names(true)
        .with_max_level(tracing::Level::TRACE)
        .init();
    let cli = Cli::parse();
    // A chunk size of 0 divides by zero in the chunk loops of `build` and in
    // `gen`; reject it here, before any lower-level code sees it.
    if let Some(0) = cli.cmd.chunk_size() {
        bail!("--chunk-size must be at least 1");
    }
    match cli.cmd {
        Cmd::Build {
            from,
            to,
            overwrite_output,
            chunk_size,
            no_spikes,
            spike_threshold,
        } => build(
            &from,
            &to,
            overwrite_output,
            chunk_size,
            no_spikes,
            spike_threshold,
        ),
        Cmd::Spikes {
            from,
            bundle,
            set,
            input,
        } => spikes(&from, &bundle, &set, &input),
        Cmd::Run {
            from,
            to,
            overwrite_output,
            chunk_size,
            spike_threshold,
        } => {
            let to = if let Some(to) = to {
                to.to_string()
            } else {
                let mut to = std::path::PathBuf::from_str(&from)?;
                to.set_extension("sim");
                to.file_name()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| anyhow!("Cannot convert path to string {to:?}"))?
                    .to_string()
            };
            build(
                &from,
                &to,
                overwrite_output,
                chunk_size,
                false,
                spike_threshold,
            )?;
            let _ = std::process::Command::new("python3")
                .current_dir(to)
                .arg("main.py")
                .status()?;
            Ok(())
        }
    }
}
