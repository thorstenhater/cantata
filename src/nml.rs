use crate::err::Result;
use crate::r#gen::ACC_VERSION;
use anyhow::anyhow;
use std::path::Path;

/// Parameter mapping from NML2 to Allen names. _Usually_ this is not needed as
/// nmlcc just produces whole catalogues.
const PARAMS: &[(&str, &str, &str)] = &[
    ("Im", "conductance", "gbar"),
    ("Ih", "conductance", "gbar"),
    ("Nap", "conductance", "gbar"),
    ("NaV", "conductance", "gbar"),
    ("Kv3_1", "conductance", "gbar"),
    ("NaTa", "conductance", "gbar"),
    ("Kd", "conductance", "gbar"),
    ("K_P", "conductance", "gbar"),
    ("Kv2like", "conductance", "gbar"),
    ("Ca_LVA", "conductance", "gbar"),
    ("Ca_HVA", "conductance", "gbar"),
    ("Im_v2", "conductance", "gbar"),
    ("NaTs", "conductance", "gbar"),
    ("SK", "conductance", "gbar"),
    ("K_T", "conductance", "gbar"),
    ("pas", "conductance", "g"),
    ("CaDynamics", "initialConcentration", "minCai"),
];

/// Even more unneeded in normal circumstances, but due to the ways of
/// serialization of decors it is --- sadly --- unavoidable.
const GLOBAL: &[(&str, &str)] = &[("Ih", "ehcn"), ("pas", "e")];

pub fn mk_acc(data: &Path) -> Result<String> {
    let data = data
        .to_str()
        .ok_or_else(|| anyhow!("Could not turn path into string"))?
        .to_string();
    let mut lems = nml2::lems::file::LemsFile::core();
    nml2::get_runtime_types(&mut lems, std::slice::from_ref(&data))?;
    let cells = nml2::acc::to_cell_list(
        &lems,
        &[data],
        &["k".to_string(), "ca".to_string(), "na".to_string()],
    )?;
    if cells.len() != 1 {
        anyhow::bail!(
            "Expected exactly one cell in NML file, got {}.",
            cells.len()
        );
    }
    let (_, cell) = cells
        .first_key_value()
        .ok_or_else(|| anyhow!("Must have at least one cell"))?;
    let mut decor = cell.decor.clone();
    for it in decor.iter_mut() {
        if let nml2::acc::Decor::Paint(_, nml2::acc::Paintable::Mech(mech, params)) = it {
            for (m, p, q) in PARAMS.iter() {
                if m != mech {
                    continue;
                }
                if let Some(v) = params.remove(*p) {
                    params.insert(q.to_string(), v);
                }
            }
            let mut sep = '/';
            let mut tail = String::new();
            for (m, g) in GLOBAL.iter() {
                if m == mech {
                    if let Some(v) = params.remove(*g) {
                        tail = format!("{sep}{g}={v}");
                        sep = ',';
                    }
                }
            }
            mech.push_str(&tail);
        }
    }
    Ok(set_acc_version(nml2::acc::Sexp::to_sexp(&decor)))
}

/// Rewrite the `.acc` meta-data version to [ACC_VERSION].
///
/// nml2 stamps its own, older, version (`nml2-0.3.1/src/acc.rs`) and Arbor's
/// loader compares the string exactly against `acc_version()`, so a verbatim
/// copy of nml2's output cannot be loaded. This touches the header *only*: it
/// claims nothing about whether the decoration below is 0.10 syntax, so the
/// substitution is reported once per file.
fn set_acc_version(acc: String) -> String {
    let Some(md) = acc.find("(meta-data") else {
        eprintln!("[WARN] NEURML-produced .acc has no meta-data header; cannot set version.");
        return acc;
    };
    let Some(vs) = acc[md..].find("(version \"") else {
        eprintln!("[WARN] NEURML-produced .acc meta-data has no version; cannot set it.");
        return acc;
    };
    let open = md + vs + "(version \"".len();
    let Some(close_rel) = acc[open..].find('"') else {
        eprintln!("[WARN] NEURML-produced .acc version string is unterminated.");
        return acc;
    };
    let close = open + close_rel;
    let found = &acc[open..close];
    if found != ACC_VERSION {
        eprintln!(
            "[WARN] NEURML-produced .acc declares version \"{found}\"; \
             rewriting the header to \"{ACC_VERSION}\" that Arbor expects. \
             The decoration itself is unvalidated against {ACC_VERSION}."
        );
    }
    format!("{}{}{}", &acc[..open], ACC_VERSION, &acc[close..])
}
