use crate::{Map, err::Result};
use anyhow::bail;
use std::path::Path;
use std::str::FromStr;

/// $key = value; used to resolve file paths
pub type Manifest = Map<String, String>;

pub type Components = Map<String, String>;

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
    // Recursively replace $key with values from manifest
    'a: loop {
        // Strip out {} to reduce ${key} to $key
        *val = val.replace(['$', '{', '}'], "$");
        for (k, v) in manifest {
            if val.contains(k) {
                *val = val.replace(k, v);
                continue 'a;
            }
        }
        if val.contains('$') {
            bail!("Unresolved marker: {val}; manifest={manifest:?}");
        }
        break;
    }
    // Replace './' with the top-level of the simulation file
    if val.starts_with("./") {
        *val = format!(
            "{}/{}",
            base.to_str().unwrap(),
            val.strip_prefix("./").unwrap()
        );
    }
    if !val.starts_with('/') {
        *val = format!("{}/{}", base.to_str().unwrap(), val);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The §5.1 catalogue of ALPHA-DESIGN.md: manifest substitution and
    //! component lookup (SUP-1 … SUP-8). Each test names its id in the doc
    //! string, so a failure points at the work item it guards.
    //!
    //! Four ids assert behaviour this module does not have yet — the W1.14 list
    //! (no substitution budget, no cycle guard, global brace stripping, and
    //! `base.to_str().unwrap()`). Those four acceptance tests are `#[ignore]`d,
    //! each with the defect in the reason, so the suite stays green and
    //! `cargo test -- --ignored` lists exactly what W1.14 owes. Every one of
    //! them has a `pin_…` companion that asserts what the code does *today*:
    //! the pin goes red when the fix lands, which is the reminder to delete it
    //! and un-ignore the acceptance test.

    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::Duration;

    /// A directory under the system temp dir that deletes itself on drop.
    ///
    /// Hand-rolled rather than `tempfile`: the crate has no dev-dependencies,
    /// and a Cargo.toml/Cargo.lock change is a bigger edit than these 20 lines.
    struct TmpDir(PathBuf);

    impl TmpDir {
        fn new(tag: &str) -> TmpDir {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("cantata-sup-{}-{tag}-{n}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("cannot create a temp dir for tests");
            TmpDir(dir)
        }

        /// A fresh sub-directory of this temp dir, created.
        fn subdir(&self, name: &str) -> PathBuf {
            let dir = self.0.join(name);
            std::fs::create_dir_all(&dir).expect("cannot create a temp sub-directory");
            dir
        }

        /// A directory path as a `String`, for use as a `components` value.
        fn dir_value(dir: &Path) -> String {
            dir.to_str().expect("temp dir is not UTF-8").to_string()
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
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

    // ----------------------------------------------------------- SUP-1 -------

    /// SUP-1: `$BASE_DIR` and `$COMPONENT_DIR` substitute, and the resolved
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

    /// SUP-1: the canonical SONATA manifest form, `$BASE_DIR` = `./`, lands
    /// inside the simulation file's directory rather than beside it.
    ///
    /// This is the shape upstream examples use, and the reason the `./` rewrite
    /// has to run *after* substitution: the marker expands to a relative path,
    /// and a relative result is base-relative.
    #[test]
    #[ignore = "SUP-1: `./x` emits base + \"/\" + \"/x\", so a canonical $BASE_DIR=\"./\" manifest yields \"base//x\" (see pin_sup_1_canonical_manifest_doubles_the_separator)"]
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

    /// SUP-1 (pin of today): a `./` result gets a second separator.
    ///
    /// `strip_prefix("./")` leaves a leading `/` when the marker's value ends in
    /// one — which `{"$BASE_DIR": "./"}`, the commonest manifest entry there is,
    /// always does — and the rewrite then joins with `format!("{base}/{val}")`.
    /// POSIX reads `base//x` as `base/x`, so no build fails on it; it is pinned
    /// because the *string* is what reaches error messages and any comparison
    /// that does not go through `Path`.
    #[test]
    fn pin_sup_1_canonical_manifest_doubles_the_separator() {
        let base = Path::new("/sim/case");
        let m = manifest(&[("$BASE_DIR", "./")]);
        let got = resolved("$BASE_DIR/networks/nodes.h5", &m, base);
        assert_eq!(got, "/sim/case//networks/nodes.h5");
        assert!(
            Path::new(&got) == Path::new("/sim/case/networks/nodes.h5"),
            "the doubled separator must stay cosmetic: {got}"
        );
    }

    /// SUP-1: `${K}` means the same thing as `$K`.
    #[test]
    #[ignore = "SUP-1 / W1.14: the brace form is rejected as an unresolved marker (see pin_sup_1_brace_form_is_an_unresolved_marker)"]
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

    /// SUP-1 (pin of today): a brace-wrapped marker resolves to nothing at all.
    ///
    /// `{` and `}` are folded into `$` before the substitution runs, so
    /// `${BASE_DIR}` becomes `$$BASE_DIR$`: the key matches the middle of it and
    /// the two synthetic `$` are left over, which the loop reports as an
    /// unresolved marker. The failure is loud, not silent — but it rejects the
    /// brace form of *every* marker, and this pin goes red the moment the brace
    /// handling is written properly (at which point sup_1_brace_form_equals_plain_form
    /// takes over and this one is deleted).
    #[test]
    fn pin_sup_1_brace_form_is_an_unresolved_marker() {
        let m = manifest(&[("$BASE_DIR", "./")]);
        let (val, res) = resolve("${BASE_DIR}/networks/nodes.h5", &m, Path::new("/sim/case"));
        let err = res.expect_err("brace form must still be broken for this pin to mean anything");
        let msg = err.to_string();
        assert!(msg.contains("Unresolved marker"), "{msg}");
        assert!(
            msg.contains(&val),
            "the error must quote the string it gave up on: {msg}"
        );
    }

    // ----------------------------------------------------------- SUP-2 -------

    /// SUP-2: a chained substitution terminates and resolves, whichever
    /// direction the chain runs.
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

    // ----------------------------------------------------------- SUP-3 -------

    /// Resolve a self-referencing key in a thread: `None` if it was still
    /// spinning after `budget`, `Some(is_error)` if it finished.
    ///
    /// A thread that does not finish is leaked and burns a core until the test
    /// process exits — the cost of asserting non-termination without a budget in
    /// the library. It is bounded to one test, and it is why the acceptance test
    /// below is `#[ignore]`d instead of running on every `cargo test`.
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

    /// SUP-3 (pin of today): a self-referencing key never terminates.
    ///
    /// `$a` expands to `$a`, so `continue 'a` restarts forever: `cantata build`
    /// on such a manifest hangs instead of failing, and nothing in the crate
    /// bounds the loop. Delete this pin when W1.14 adds a budget or a cycle
    /// guard and sup_3_self_reference_is_an_error goes green.
    #[test]
    fn pin_sup_3_self_reference_never_terminates() {
        assert!(
            self_reference_outcome(Duration::from_millis(200)).is_none(),
            "W1.14 looks fixed: a self-referencing manifest key now terminates. \
             Un-ignore sup_3_self_reference_is_an_error and delete this pin."
        );
    }

    /// SUP-3: a self-referencing key is an error, not a hang.
    #[test]
    #[ignore = "SUP-3 / W1.14: no substitution budget and no cycle guard in resolve_manifest"]
    fn sup_3_self_reference_is_an_error() {
        match self_reference_outcome(Duration::from_secs(5)) {
            None => panic!("resolve_manifest did not terminate on a self-referencing key"),
            Some(false) => panic!("resolve_manifest accepted a self-referencing key"),
            Some(true) => {}
        }
    }

    // ----------------------------------------------------------- SUP-4 -------

    /// SUP-4: an unresolved marker is an error that quotes both the offending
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

    /// SUP-4: a marker that only appears *after* a chain is still caught.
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

    // ----------------------------------------------------------- SUP-5 -------

    /// SUP-5: braces that are not part of a marker survive untouched.
    #[test]
    #[ignore = "SUP-5 / W1.14: braces are folded into `$` globally, so a value that legitimately contains them is corrupted"]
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

    /// SUP-5 (pin of today): a value containing braces is not preserved.
    ///
    /// Asserted loosely on purpose — it accepts *either* failure shape, because
    /// which one depends on whether braces are stripped or folded into `$`, and
    /// both fail SUP-5: the value is either silently rewritten (`dir{a}` →
    /// `dira`, so the path points at a directory that does not exist) or rejected
    /// as an unresolved marker. What must never happen is a silent success that
    /// drops them, and that is the one thing this pin forbids.
    #[test]
    fn pin_sup_5_non_marker_braces_are_not_preserved() {
        let m = manifest(&[("$BASE_DIR", "./")]);
        let untouched = "/sim/case/dir{a}/f.h5";
        let (out, res) = resolve("dir{a}/f.h5", &m, Path::new("/sim/case"));
        let got = res.ok().map(|()| out);
        assert_ne!(
            got.as_deref(),
            Some(untouched),
            "SUP-5 is satisfied: braces survived. Delete this pin and un-ignore sup_5_… (W1.14)."
        );
    }

    // ----------------------------------------------------------- SUP-6 -------

    /// SUP-6: `./x` and `x` both resolve against the base directory.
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

    // ----------------------------------------------------------- SUP-7 -------

    /// SUP-7: the first hit wins, and "first" is `components` key order.
    ///
    /// `find_component` iterates `components.values()`, and `Map` is a
    /// `BTreeMap`, so insertion order is irrelevant: the entry with the
    /// lexicographically smallest key is searched first. Deliberately asserted by
    /// inserting the winner last, because a SONATA `components` object is a JSON
    /// mapping whose order a user controls and a config must not depend on.
    #[test]
    fn sup_7_first_component_hit_wins_in_key_order() {
        let tmp = TmpDir::new("find");
        let dir_a = tmp.subdir("dir_a");
        let dir_b = tmp.subdir("dir_b");
        for dir in [&dir_a, &dir_b] {
            std::fs::write(dir.join("m.acc"), b"x").expect("cannot write the fixture");
        }
        let mut components = Components::new();
        components.insert("z_last".to_string(), TmpDir::dir_value(&dir_a));
        components.insert("a_first".to_string(), TmpDir::dir_value(&dir_b));

        let found = find_component("m.acc", &components).expect("file is in both components");
        assert_eq!(
            found,
            dir_b.join("m.acc"),
            "the smallest key must win, not the first inserted"
        );
    }

    /// SUP-7: a component that does not hold the file is skipped, not fatal.
    #[test]
    fn sup_7_search_continues_past_a_miss() {
        let tmp = TmpDir::new("find2");
        let empty = tmp.subdir("empty");
        let holder = tmp.subdir("holder");
        std::fs::write(holder.join("m.acc"), b"x").expect("cannot write the fixture");

        let mut components = Components::new();
        components.insert("a_empty".to_string(), TmpDir::dir_value(&empty));
        components.insert("z_holder".to_string(), TmpDir::dir_value(&holder));

        let found =
            find_component("m.acc", &components).expect("the second component holds the file");
        assert_eq!(found, holder.join("m.acc"));
    }

    /// SUP-7: a miss names the file.
    #[test]
    fn sup_7_miss_names_the_file() {
        let tmp = TmpDir::new("find3");
        let empty = tmp.subdir("empty");
        let mut components = Components::new();
        components.insert("a_empty".to_string(), TmpDir::dir_value(&empty));

        for case in [&components, &Components::new()] {
            let err = find_component("cells.morphologies.h5", case)
                .expect_err("nothing in these components can hold the file");
            assert!(
                err.to_string().contains("cells.morphologies.h5"),
                "the message must name the missing resource: {err}"
            );
        }
    }

    // ----------------------------------------------------------- SUP-8 -------

    #[cfg(unix)]
    fn non_utf8_base(name: &str) -> PathBuf {
        use std::os::unix::ffi::OsStringExt;
        let mut bytes = std::ffi::OsString::from(name).into_vec();
        bytes.push(0xff); // an invalid UTF-8 byte, as a filesystem name can hold
        PathBuf::from(std::ffi::OsString::from_vec(bytes))
    }

    /// SUP-8 (pin of today): a non-UTF8 base path panics.
    ///
    /// `base.to_str().unwrap()` — the A1 class: a path the *filesystem* accepts
    /// aborts the process instead of returning an error naming it. Covers the
    /// relative branch (sup.rs:48); the `./` branch (sup.rs:43) unwraps the same
    /// way and is covered by the acceptance test.
    #[cfg(unix)]
    #[test]
    #[should_panic]
    fn pin_sup_8_non_utf8_base_panics() {
        let base = non_utf8_base("/sim/case");
        let mut val = "nodes.h5".to_string();
        let _ = resolve_manifest(&mut val, &Manifest::new(), &base);
    }

    /// SUP-8: a non-UTF8 base path is an error that names the path.
    #[cfg(unix)]
    #[test]
    #[ignore = "SUP-8 / W1.14: base.to_str().unwrap() at sup.rs:43 and sup.rs:48 must become an error"]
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
