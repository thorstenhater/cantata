use crate::{
    Map,
    err::{Context, Result},
};
use anyhow::anyhow;
use anyhow::bail;
use hdf5_metno as hdf5;
use std::path::Path;
use std::str::FromStr;

/// $key = value; used to resolve file paths
pub type Manifest = Map<String, String>;

pub type Components = Map<String, String>;

pub fn ds_suffix(ds: &hdf5::Location) -> Result<String> {
    Ok(ds
        .name()
        .rsplit_once('/')
        .ok_or_else(|| anyhow!("HDF5 names require a / separator, got {}", ds.name()))?
        .1
        .to_string())
}

pub fn get_int_array<T>(ds: &hdf5::Dataset, expected_size: usize) -> Result<Vec<T>>
where
    T: hdf5::H5Type
        + Clone
        + Copy
        + TryFrom<u16>
        + TryFrom<i32>
        + TryFrom<i64>
        + TryFrom<u16>
        + TryFrom<u32>
        + TryFrom<u64>,
{
    use hdf5_metno::types::TypeDescriptor::*;
    use hdf5_metno::types::*;
    if ds.ndim() != 1 {
        bail!("Attribute  must be 1d integer array ndim={}.", ds.ndim());
    }
    if ds.size() == 0 {
        bail!(
            "Attribute  must have size {expected_size}, have {}.",
            ds.size()
        );
    }
    let dtype = ds.dtype()?.to_descriptor();
    let inner = match dtype {
        Ok(FixedArray(inner, _)) => *inner,
        Ok(VarLenArray(inner)) => *inner,
        Ok(inner) => inner,
        _ => bail!("Attribute  must be 1d integer array, found dtype={dtype:?}."),
    };
    let res: Option<Vec<T>> = match inner {
        Integer(IntSize::U4) => {
            let arr = ds.read_1d::<i32>()?;
            if arr.len() != expected_size {
                bail!(
                    "Attribute u32  must have size {expected_size}, have {}.",
                    arr.len()
                );
            }
            arr.iter()
                .map(|x| T::try_from(*x))
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        }
        Integer(IntSize::U8) => {
            let arr = ds.read_1d::<i64>()?;
            if arr.len() != expected_size {
                bail!(
                    "Attribute must have size {expected_size}, have {}.",
                    arr.len()
                );
            }
            arr.iter()
                .map(|x| T::try_from(*x))
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        }
        Unsigned(IntSize::U2) => {
            let arr = ds.read_1d::<u16>()?;
            if arr.len() != expected_size {
                bail!(
                    "Attribute must have size {expected_size}, have {}.",
                    arr.len()
                );
            }
            arr.iter()
                .map(|x| T::try_from(*x))
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        }
        Unsigned(IntSize::U4) => {
            let arr = ds.read_1d::<u32>()?;
            if arr.len() != expected_size {
                bail!(
                    "Attribute must have size {expected_size}, have {}.",
                    arr.len()
                );
            }
            arr.iter()
                .map(|x| T::try_from(*x))
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        }
        Unsigned(IntSize::U8) => {
            let arr = ds.read_1d::<u64>()?;
            if arr.len() != expected_size {
                bail!(
                    "Attribute must have size {expected_size}, have {}.",
                    arr.len()
                );
            }
            arr.iter()
                .map(|x| T::try_from(*x))
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        }
        _ => bail!("Unexpected int array type {:?}", inner),
    };
    if let Some(vs) = res {
        Ok(vs)
    } else {
        bail!("Could not convert dataset to output format");
    }
}

pub trait IsFloat {
    fn float(x: f32) -> Self;
    fn double(x: f64) -> Self;
}

impl IsFloat for f64 {
    fn float(x: f32) -> f64 {
        x as f64
    }
    fn double(x: f64) -> f64 {
        x
    }
}

impl IsFloat for f32 {
    fn float(x: f32) -> f32 {
        x
    }
    fn double(x: f64) -> f32 {
        x as f32
    }
}

pub fn get_float_array<T>(ds: &hdf5::Dataset, expected_size: usize) -> Result<Vec<T>>
where
    T: hdf5::H5Type + Clone + Copy + IsFloat,
{
    use hdf5_metno::types::TypeDescriptor::*;
    use hdf5_metno::types::*;
    if ds.ndim() != 1 {
        bail!("Attribute  must be 1d float array ndim={}.", ds.ndim());
    }
    if ds.size() != expected_size {
        bail!(
            "Attribute must have size {expected_size}, have {}.",
            ds.size()
        );
    }
    let dtype = ds.dtype()?.to_descriptor();
    let inner = match dtype {
        Ok(FixedArray(inner, _)) => *inner,
        Ok(VarLenArray(inner)) => *inner,
        Ok(inner) => inner,
        _ => bail!("Attribute  must be 1d integer array, found dtype={dtype:?}."),
    };
    let res: Vec<T> = match inner {
        Float(FloatSize::U4) => {
            let arr = ds.read_1d::<f32>()?;
            if arr.len() != expected_size {
                bail!(
                    "Attribute u32  must have size {expected_size}, have {}.",
                    arr.len()
                );
            }
            arr.iter().map(|x| T::float(*x)).collect()
        }
        Float(FloatSize::U8) => {
            let arr = ds.read_1d::<f64>()?;
            if arr.len() != expected_size {
                bail!(
                    "Attribute must have size {expected_size}, have {}.",
                    arr.len()
                );
            }
            arr.iter().map(|x| T::double(*x)).collect()
        }
        _ => bail!("Unexpected float array type {:?}", inner),
    };
    Ok(res)
}

pub fn get_float_array_unsized<T>(ds: &hdf5::Dataset) -> Result<(usize, Vec<T>)>
where
    T: hdf5::H5Type + Clone + Copy + IsFloat,
{
    let size = ds.size();
    Ok((size, get_float_array::<T>(ds, size)?))
}

pub fn get_int_array_unsized<T>(ds: &hdf5::Dataset) -> Result<(usize, Vec<T>)>
where
    T: hdf5::H5Type
        + Clone
        + Copy
        + TryFrom<u16>
        + TryFrom<i32>
        + TryFrom<i64>
        + TryFrom<u16>
        + TryFrom<u32>
        + TryFrom<u64>,
{
    let size = ds.size();
    Ok((size, get_int_array::<T>(ds, size)?))
}

pub fn get_float_dataset_unsized<T>(group: &hdf5::Group, nm: &str) -> Result<(usize, Vec<T>)>
where
    T: hdf5::H5Type + Clone + Copy + IsFloat,
{
    let Ok(ds) = group.dataset(nm) else {
        bail!("Attribute '{nm}' must be 1d array.");
    };
    get_float_array_unsized::<T>(&ds).with_context(|| format!("Reading float dataset {nm}"))
}

pub fn get_int_dataset_unsized<T>(group: &hdf5::Group, nm: &str) -> Result<(usize, Vec<T>)>
where
    T: hdf5::H5Type
        + Clone
        + Copy
        + TryFrom<u16>
        + TryFrom<i32>
        + TryFrom<i64>
        + TryFrom<u16>
        + TryFrom<u32>
        + TryFrom<u64>,
{
    let Ok(ds) = group.dataset(nm) else {
        bail!("Attribute '{nm}' must be 1d array.");
    };
    get_int_array_unsized::<T>(&ds).with_context(|| format!("Reading int dataset {nm}"))
}

pub fn get_int_dataset<T>(group: &hdf5::Group, nm: &str, expected_size: usize) -> Result<Vec<T>>
where
    T: hdf5::H5Type
        + Clone
        + Copy
        + TryFrom<u16>
        + TryFrom<i32>
        + TryFrom<i64>
        + TryFrom<u16>
        + TryFrom<u32>
        + TryFrom<u64>,
{
    let Ok(ds) = group.dataset(nm) else {
        bail!("Attribute '{nm}' must be 1d array.");
    };
    get_int_array::<T>(&ds, expected_size)
        .with_context(|| format!("Reading int dataset {nm} (size={expected_size})"))
}

pub fn get_float_dataset<T>(group: &hdf5::Group, nm: &str, expected_size: usize) -> Result<Vec<T>>
where
    T: hdf5::H5Type + Clone + Copy + IsFloat,
{
    let Ok(ds) = group.dataset(nm) else {
        bail!("Attribute '{nm}' must be 1d array.");
    };
    get_float_array::<T>(&ds, expected_size)
        .with_context(|| format!("Reading float dataset {nm} (size={expected_size})"))
}

const MAX_FUEL: u64 = 250;

pub fn find_component(file: &str, components: &Map<String, String>) -> Result<std::path::PathBuf> {
    for pth in components.values() {
        let mut src = std::path::PathBuf::from_str(pth)?;
        src.push(file);
        if src.exists() {
            return Ok(src);
        }
        src.pop();
    }
    bail!("Couldn't find required resource {file}");
}

pub fn resolve_manifest(val: &mut String, manifest: &Manifest, base: &Path) -> Result<()> {
    // fuel: whenever we exceed this many iterations, we assume a cycle in the
    // substitution and bail.
    let mut fuel = MAX_FUEL;
    // Recursively replace $key with values from manifest
    'a: while fuel > 0 {
        for (k, v) in manifest {
            if val.contains(k) {
                *val = val.replace(k, v);
                fuel -= 1;
                continue 'a;
            }
            let k = format!("${{{}}}", k.trim_start_matches('$'));
            if val.contains(&k) {
                *val = val.replace(&k, v);
                fuel -= 1;
                continue 'a;
            }
        }
        if val.contains('$') {
            bail!("Unresolved marker: {val}; manifest={manifest:?}");
        }
        break;
    }
    if fuel == 0 {
        bail!(
            "Resource path '{val}' probably contains a cyclical reference; failed to resolve after {MAX_FUEL}"
        );
    }
    let base = if let Some(s) = base.to_str() {
        s.to_string()
    } else {
        bail!(
            "Could not interpret '{}' as a valid UTF8 path.",
            base.to_string_lossy()
        );
    };
    // Replace './' or .// with the top-level of the simulation file
    if let Some(sfx) = val.strip_prefix(".//") {
        *val = format!("{base}/{sfx}");
    }
    if let Some(sfx) = val.strip_prefix("./") {
        *val = format!("{base}/{sfx}");
    }
    if !val.starts_with('/') {
        *val = format!("{base}/{val}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tmp::TmpDir;
    use std::path::PathBuf;
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::Duration;

    pub fn dir_value(dir: &Path) -> String {
        dir.to_str().expect("temp dir is not UTF-8").to_string()
    }

    fn manifest(pairs: &[(&str, &str)]) -> Manifest {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    /// Resolve a copy of `val`, keeping the input so a test can compare forms.
    fn resolve(val: &str, m: &Manifest, base: &Path) -> (String, Result<()>) {
        let mut out = val.to_string();
        let res = resolve_manifest(&mut out, m, base);
        (out, res)
    }

    /// The resolved value; panics with the error if resolution failed.
    fn resolved(val: &str, m: &Manifest, base: &Path) -> String {
        let (out, res) = resolve(val, m, base);
        res.unwrap_or_else(|e| panic!("resolving {val} failed: {e}"));
        out
    }

    /// `$BASE_DIR` and `$COMPONENT_DIR` substitute, and the resolved
    /// value is the file path the caller meant.
    #[test]
    fn sup_1_base_dir_and_component_dir_substitute() {
        let base = Path::new("/sim/case");
        let m = manifest(&[
            ("$BASE_DIR", "/sim/case"),
            ("$COMPONENT_DIR", "/sim/case/components"),
        ]);
        assert_eq!(
            resolved("$BASE_DIR/networks/nodes.h5", &m, base),
            "/sim/case/networks/nodes.h5"
        );
        assert_eq!(
            resolved("$COMPONENT_DIR/morphologies/m.opendendrite", &m, base),
            "/sim/case/components/morphologies/m.opendendrite"
        );
    }

    /// the canonical SONATA manifest form, `$BASE_DIR` = `./`, lands
    /// inside the simulation file's directory rather than beside it.
    ///
    /// This is the shape upstream examples use, and the reason the `./` rewrite
    /// has to run *after* substitution: the marker expands to a relative path,
    /// and a relative result is base-relative.
    #[test]
    fn sup_1_canonical_manifest_is_base_relative() {
        let base = Path::new("/sim/case");
        let m = manifest(&[("$BASE_DIR", "./"), ("$COMPONENT_DIR", "./components")]);
        assert_eq!(
            resolved("$BASE_DIR/networks/nodes.h5", &m, base),
            "/sim/case/networks/nodes.h5"
        );
        assert_eq!(
            resolved("$COMPONENT_DIR/cells.motion_bouton.h5", &m, base),
            "/sim/case/components/cells.motion_bouton.h5"
        );
    }

    /// `${K}` means the same thing as `$K`.
    #[test]
    fn sup_1_brace_form_equals_plain_form() {
        let base = Path::new("/sim/case");
        let m = manifest(&[("$BASE_DIR", "./"), ("$COMPONENT_DIR", "./components")]);
        for (plain, braced) in [
            (
                "$BASE_DIR/networks/nodes.h5",
                "${BASE_DIR}/networks/nodes.h5",
            ),
            (
                "$COMPONENT_DIR/m.opendendrite",
                "${COMPONENT_DIR}/m.opendendrite",
            ),
        ] {
            let want = resolved(plain, &m, base);
            assert_eq!(
                resolved(braced, &m, base),
                want,
                "{braced} must mean {plain}"
            );
        }
    }

    /// a chained substitution terminates and resolves, whichever direction the
    /// chain runs.
    ///
    /// `Map` is a `BTreeMap`, so keys are visited in sorted order and one pass
    /// can hit the tail of a chain before its head; the restart-on-replace loop
    /// is what makes that work, and this is the test that says so.
    #[test]
    fn sup_2_chained_substitution_terminates_and_resolves() {
        let base = Path::new("/sim/case");
        let forwards = manifest(&[("$A", "$B/sub"), ("$B", "/data")]);
        assert_eq!(
            resolved("$A/nodes.h5", &forwards, base),
            "/data/sub/nodes.h5"
        );

        // The chain's tail is the key BTreeMap visits first, so the head has to
        // be found on a later pass.
        let backwards = manifest(&[("$Z", "root"), ("$Y", "$Z/deep")]);
        assert_eq!(
            resolved("$Y/x/$Z", &backwards, base),
            "/sim/case/root/deep/x/root"
        );

        // Three levels, and the result is relative, so base applies at the end.
        let deep = manifest(&[("$A", "$B/$C"), ("$B", "one"), ("$C", "two")]);
        assert_eq!(resolved("$A/f", &deep, base), "/sim/case/one/two/f");
    }

    /// Resolve a self-referencing key in a thread: `None` if it was still
    /// spinning after `budget`, `Some(is_error)` if it finished.
    fn self_reference_outcome(budget: Duration) -> Option<bool> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let m = manifest(&[("$a", "$a")]);
            let mut val = "$a".to_string();
            let res = resolve_manifest(&mut val, &m, Path::new("/sim"));
            let _ = tx.send(res.is_err());
        });
        match rx.recv_timeout(budget) {
            Ok(is_error) => Some(is_error),
            // A panic in that thread is also an answer: it stopped spinning.
            Err(RecvTimeoutError::Disconnected) => Some(false),
            Err(RecvTimeoutError::Timeout) => None,
        }
    }

    /// a self-referencing key is an error, not a hang.
    #[test]
    fn sup_3_self_reference_is_an_error() {
        match self_reference_outcome(Duration::from_secs(5)) {
            None => panic!("resolve_manifest did not terminate on a self-referencing key"),
            Some(false) => panic!("resolve_manifest accepted a self-referencing key"),
            Some(true) => {}
        }
    }

    /// an unresolved marker is an error that quotes both the offending
    /// value and the manifest that could not resolve it.
    ///
    /// The message is the product here: an upstream config with a manifest entry
    /// cantata does not know is indistinguishable from a typo without it.
    #[test]
    fn sup_4_unresolved_marker_quotes_value_and_manifest() {
        let m = manifest(&[("$BASE_DIR", "./")]);
        let (val, res) = resolve("$STIM_DIR/spikes.h5", &m, Path::new("/sim/case"));
        let err = res.expect_err("an unresolved marker must not resolve to a path");
        let msg = err.to_string();
        assert!(
            msg.contains("$STIM_DIR/spikes.h5"),
            "message must quote the value: {msg}"
        );
        assert!(
            msg.contains("$BASE_DIR"),
            "message must quote the manifest: {msg}"
        );
        assert_eq!(
            val, "$STIM_DIR/spikes.h5",
            "a failed resolution must not half-rewrite the value"
        );
    }

    /// a marker that only appears *after* a chain is still caught.
    ///
    /// `$A` is defined, `$B` is not: the chain resolves as far as it can and the
    /// leftover marker has to stop the build rather than leave a path with a `$`
    /// in it for the filesystem to reject three layers away.
    #[test]
    fn sup_4_marker_left_by_a_chain_is_caught() {
        let m = manifest(&[("$A", "$B/deep"), ("$BASE_DIR", "./")]);
        let (val, res) = resolve("$A/f.h5", &m, Path::new("/sim/case"));
        let err = res.expect_err("a leftover $B must be an error");
        let msg = err.to_string();
        assert!(
            msg.contains("$B/deep/f.h5"),
            "the message must quote the half-resolved value: {msg}"
        );
        assert_eq!(val, "$B/deep/f.h5");
    }

    /// braces that are not part of a marker survive untouched.
    #[test]
    fn sup_5_non_marker_braces_survive_untouched() {
        let base = Path::new("/sim/case");
        let m = manifest(&[("$BASE_DIR", "./")]);
        for (val, want) in [
            ("dir{a}/f.h5", "/sim/case/dir{a}/f.h5"),
            ("run[0]{x}/f.h5", "/sim/case/run[0]{x}/f.h5"),
            ("$BASE_DIR/we{ird}/f.h5", "/sim/case/we{ird}/f.h5"),
        ] {
            assert_eq!(resolved(val, &m, base), want, "{val} must keep its braces");
        }
    }

    /// `./x` and `x` both resolve against the base directory.
    #[test]
    fn sup_6_relative_forms_resolve_against_base() {
        let base = Path::new("/sim/case");
        let m = Manifest::new();
        assert_eq!(resolved("./nodes.h5", &m, base), "/sim/case/nodes.h5");
        assert_eq!(resolved("nodes.h5", &m, base), "/sim/case/nodes.h5");
        assert_eq!(resolved("sub/nodes.h5", &m, base), "/sim/case/sub/nodes.h5");
        // Beyond §5.1, pinned because a caller may rely on it: only a *leading*
        // `./` is rewritten, so an inner one is carried into the result.
        assert_eq!(resolved("a/./b", &m, base), "/sim/case/a/./b");
    }

    /// SUP-6: an absolute path is left alone, byte for byte.
    #[test]
    fn sup_6_absolute_path_is_left_alone() {
        let base = Path::new("/sim/case");
        let m = manifest(&[("$EXT", "/elsewhere")]);
        assert_eq!(
            resolved("/elsewhere/nodes.h5", &m, base),
            "/elsewhere/nodes.h5"
        );
        assert_eq!(resolved("$EXT/nodes.h5", &m, base), "/elsewhere/nodes.h5");
    }

    /// the first hit wins, and "first" is `components` key order.
    ///
    /// `find_component` iterates `components.values()`, and `Map` is a
    /// `BTreeMap`, so insertion order is irrelevant: the entry with the
    /// lexicographically smallest key is searched first. Deliberately asserted by
    /// inserting the winner last, because a SONATA `components` object is a JSON
    /// mapping whose order a user controls and a config must not depend on.
    #[test]
    fn sup_7_first_component_hit_wins_in_key_order() {
        let tmp = TmpDir::new("find").unwrap();
        let dir_a = tmp.subdir("dir_a").unwrap();
        let dir_b = tmp.subdir("dir_b").unwrap();
        for dir in [&dir_a, &dir_b] {
            std::fs::write(dir.join("m.acc"), b"x").expect("cannot write the fixture");
        }
        let mut components = Components::new();
        components.insert("z_last".to_string(), dir_value(&dir_a));
        components.insert("a_first".to_string(), dir_value(&dir_b));

        let found = find_component("m.acc", &components).expect("file is in both components");
        assert_eq!(
            found,
            dir_b.join("m.acc"),
            "the smallest key must win, not the first inserted"
        );
    }

    /// a component that does not hold the file is skipped, not fatal.
    #[test]
    fn sup_7_search_continues_past_a_miss() {
        let tmp = TmpDir::new("find2").unwrap();
        let empty = tmp.subdir("empty").unwrap();
        let holder = tmp.subdir("holder").unwrap();
        std::fs::write(holder.join("m.acc"), b"x").expect("cannot write the fixture");

        let mut components = Components::new();
        components.insert("a_empty".to_string(), dir_value(&empty));
        components.insert("z_holder".to_string(), dir_value(&holder));

        let found =
            find_component("m.acc", &components).expect("the second component holds the file");
        assert_eq!(found, holder.join("m.acc"));
    }

    /// a miss names the file.
    #[test]
    fn sup_7_miss_names_the_file() {
        let tmp = TmpDir::new("find3").unwrap();
        let empty = tmp.subdir("empty").unwrap();
        let mut components = Components::new();
        components.insert("a_empty".to_string(), dir_value(&empty));

        for case in [&components, &Components::new()] {
            let err = find_component("cells.morphologies.h5", case)
                .expect_err("nothing in these components can hold the file");
            assert!(
                err.to_string().contains("cells.morphologies.h5"),
                "the message must name the missing resource: {err}"
            );
        }
    }

    #[cfg(unix)]
    fn non_utf8_base(name: &str) -> PathBuf {
        use std::os::unix::ffi::OsStringExt;
        let mut bytes = std::ffi::OsString::from(name).into_vec();
        bytes.push(0xff); // an invalid UTF-8 byte, as a filesystem name can hold
        PathBuf::from(std::ffi::OsString::from_vec(bytes))
    }

    /// a non-UTF8 base path is an error that names the path.
    #[cfg(unix)]
    #[test]
    fn sup_8_non_utf8_base_is_a_typed_error() {
        let base = non_utf8_base("/sim/case");
        let lossy = base.to_string_lossy().to_string();
        for val in ["nodes.h5", "./nodes.h5"] {
            let (_, res) = resolve(val, &Manifest::new(), &base);
            let err = res.expect_err("a non-UTF8 base must not resolve");
            assert!(
                err.to_string().contains(&lossy),
                "the message must name the base path ({lossy}); the wording is the fixer's choice: {err}"
            );
        }
    }
}
