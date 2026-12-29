//! Layered YAML profile loading.
//!
//! A model profile can inherit shared settings from `base.yaml`. The base file
//! is optional and may be selected explicitly, discovered next to the profile,
//! or discovered in the per-user config directory:
//!
//! 1. `extends:` / `base:` keys inside the profile (a path or list of paths)
//! 2. an explicit `--base FILE`
//! 3. auto-discovery, lowest priority first: `$LLAMA_CONFIG_DIR/base.yaml`,
//!    then `base.yaml` beside the profile
//!
//! Layers are deep-merged: mappings merge recursively and scalar or sequence
//! values from the later layer replace earlier ones. `extra_args` is merged by
//! flag instead of wholesale, so a model profile can add or replace a single
//! engine flag without repeating the whole block. `extra_args_remove` drops
//! inherited flags by name.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

use anyhow::Context;
use serde_yaml_ng::{Mapping, Value};

use super::yaml::ExecutionProfile;

/// Maximum number of nested `extends` hops.
const MAX_DEPTH: usize = 16;

/// How the shared base profile is selected.
#[derive(Debug, Clone, Copy)]
pub enum BaseLayer<'a> {
    /// Discover `base.yaml` next to the profile and in the config directory.
    Auto,
    /// Do not load a base profile unless the profile has explicit `extends`.
    Disabled,
    /// Use this file as the base profile.
    Path(&'a Path),
}

/// A profile after base layering, with its provenance preserved for inspection.
#[derive(Debug)]
pub struct LoadedProfile {
    /// Deserialized, fully merged profile.
    pub profile: ExecutionProfile,
    /// Directory of the top-level profile.
    pub base_dir: PathBuf,
    /// Files that contributed, root-most first.
    pub sources: Vec<PathBuf>,
    /// Merged YAML document, useful for `llama config` output.
    pub merged: Value,
}

impl LoadedProfile {
    /// Load a profile and merge its base layers.
    pub fn load(path: &Path, base: BaseLayer<'_>) -> anyhow::Result<Self> {
        let top = std::fs::canonicalize(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;

        let mut loader = Loader {
            base,
            stack: Vec::new(),
            sources: Vec::new(),
        };
        let merged = loader.load_file(&top, 0, true)?;

        let profile: ExecutionProfile = serde_yaml_ng::from_value(merged.clone())
            .with_context(|| format!("invalid YAML config {}", top.display()))?;
        let base_dir = top
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        Ok(Self {
            profile,
            base_dir,
            sources: loader.sources,
            merged,
        })
    }

    /// Merged profile rendered as YAML.
    pub fn merged_yaml(&self) -> anyhow::Result<String> {
        serde_yaml_ng::to_string(&self.merged).context("failed to render merged profile")
    }
}

/// Per-user configuration directory for `llama`, when explicitly configured.
///
/// Automatic `base.yaml` discovery uses this directory only when
/// `LLAMA_CONFIG_DIR` is set, which keeps behavior deterministic for projects
/// that do not opt in.
pub fn config_dir() -> Option<PathBuf> {
    std::env::var_os("LLAMA_CONFIG_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

struct Loader<'a> {
    base: BaseLayer<'a>,
    stack: Vec<PathBuf>,
    sources: Vec<PathBuf>,
}

impl Loader<'_> {
    fn load_file(
        &mut self,
        path: &Path,
        depth: usize,
        apply_base_selection: bool,
    ) -> anyhow::Result<Value> {
        if depth > MAX_DEPTH {
            anyhow::bail!("profile inheritance is deeper than {MAX_DEPTH} levels");
        }
        if self.stack.iter().any(|entry| entry == path) {
            let chain = self
                .stack
                .iter()
                .map(PathBuf::as_path)
                .chain(std::iter::once(path))
                .map(|entry| entry.display().to_string())
                .collect::<Vec<_>>()
                .join(" -> ");
            anyhow::bail!("profile inheritance cycle: {chain}");
        }
        self.stack.push(path.to_path_buf());

        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;
        let mut layer = serde_yaml_ng::from_str::<Value>(&contents)
            .with_context(|| format!("invalid YAML config {}", path.display()))?;
        let mapping = layer
            .as_mapping_mut()
            .ok_or_else(|| anyhow::anyhow!("profile must be a YAML mapping"))?;

        let extends = take_extends(mapping)
            .with_context(|| format!("invalid YAML config {}", path.display()))?;
        let parents = self.base_files(path, extends, apply_base_selection);
        let directory = path.parent().unwrap_or_else(|| Path::new("."));
        rebase_paths(&mut layer, directory);

        let mut merged = Mapping::new();
        for parent in parents {
            let parent_value = self.load_file(&parent, depth + 1, false)?;
            merged = merge_mappings(merged, into_mapping(parent_value)?);
        }
        merged = merge_mappings(merged, into_mapping(layer)?);

        self.stack.pop();
        if !self.sources.contains(&path.to_path_buf()) {
            self.sources.push(path.to_path_buf());
        }
        Ok(Value::Mapping(merged))
    }

    /// Parent files for one layer, root-most first.
    fn base_files(
        &self,
        path: &Path,
        explicit: Option<Vec<PathBuf>>,
        apply_base_selection: bool,
    ) -> Vec<PathBuf> {
        let directory = path.parent().unwrap_or_else(|| Path::new("."));

        if let Some(files) = explicit {
            return files
                .into_iter()
                .map(|file| canonical_or(resolve_relative(directory, file)))
                .collect();
        }

        if !apply_base_selection {
            return Vec::new();
        }

        match self.base {
            BaseLayer::Disabled => Vec::new(),
            BaseLayer::Path(base) => {
                let base = if base.is_absolute() {
                    base.to_path_buf()
                } else {
                    std::env::current_dir()
                        .map_or_else(|_| base.to_path_buf(), |cwd| cwd.join(base))
                };
                vec![canonical_or(base)]
            }
            BaseLayer::Auto => {
                let mut found = Vec::new();
                if let Some(config_dir) = config_dir() {
                    push_base(&config_dir.join("base.yaml"), path, &mut found);
                }
                push_base(&directory.join("base.yaml"), path, &mut found);
                found
            }
        }
    }
}

fn push_base(candidate: &Path, current: &Path, found: &mut Vec<PathBuf>) {
    let Ok(canonical) = candidate.canonicalize() else {
        return;
    };
    if canonical != current && !found.contains(&canonical) {
        found.push(canonical);
    }
}

fn canonical_or(path: PathBuf) -> PathBuf {
    path.canonicalize().unwrap_or(path)
}

fn resolve_relative(base_dir: &Path, path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        base_dir.join(path)
    }
}

fn into_mapping(value: Value) -> anyhow::Result<Mapping> {
    match value {
        Value::Mapping(mapping) => Ok(mapping),
        _ => anyhow::bail!("profile must be a YAML mapping"),
    }
}

/// Remove and validate the `extends` / `base` control key.
fn take_extends(mapping: &mut Mapping) -> anyhow::Result<Option<Vec<PathBuf>>> {
    let explicit = mapping.remove("extends");
    let alias = mapping.remove("base");
    let value = explicit.or(alias);

    let Some(value) = value else {
        return Ok(None);
    };
    match value {
        Value::Null => Ok(Some(Vec::new())),
        Value::String(path) => Ok(Some(vec![PathBuf::from(path)])),
        Value::Sequence(items) => {
            let mut paths = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::String(path) => paths.push(PathBuf::from(path)),
                    _ => anyhow::bail!("extends must contain only file paths"),
                }
            }
            Ok(Some(paths))
        }
        _ => anyhow::bail!("extends must be a path or a list of paths"),
    }
}

/// Rewrite profile-relative path values to absolute paths for this layer.
fn rebase_paths(value: &mut Value, directory: &Path) {
    let Some(mapping) = value.as_mapping_mut() else {
        return;
    };
    if let Some(Value::Mapping(paths)) = mapping.get_mut("paths") {
        for key in ["bin_dir", "models_dir", "model_dir"] {
            rebase_field(paths, key, directory);
        }
    }
    if let Some(Value::Mapping(prompt)) = mapping.get_mut("prompt") {
        for key in ["system_file", "chat_template_file"] {
            rebase_field(prompt, key, directory);
        }
    }
}

fn rebase_field(mapping: &mut Mapping, key: &str, directory: &Path) {
    let Some(Value::String(path)) = mapping.get_mut(key) else {
        return;
    };
    if Path::new(path.as_str()).is_relative() {
        *path = normalize_path(&directory.join(path.as_str()))
            .to_string_lossy()
            .into_owned();
    }
}

/// Resolve `.` and `..` components without touching the filesystem.
fn normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = normalized.components().next_back().is_some_and(|last| {
                    !matches!(
                        last,
                        Component::RootDir | Component::Prefix(_) | Component::ParentDir
                    )
                });
                if can_pop {
                    normalized.pop();
                } else {
                    normalized.push(component.as_os_str());
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn merge_mappings(mut base: Mapping, overlay: Mapping) -> Mapping {
    let child_removals = string_list(overlay.get("extra_args_remove"));
    let had_args = base.contains_key("extra_args") || overlay.contains_key("extra_args");

    if had_args {
        let mut args = string_list(base.get("extra_args"));
        remove_flag_groups(&mut args, &child_removals);
        if overlay.contains_key("extra_args") {
            let child_args = string_list(overlay.get("extra_args"));
            args = if child_args.is_empty() {
                Vec::new()
            } else {
                overlay_flag_groups(&args, &child_args)
            };
        }
        base.insert(string_value("extra_args"), string_sequence(args));
    }

    let mut removals = string_list(base.get("extra_args_remove"));
    for removal in child_removals {
        if !removals.contains(&removal) {
            removals.push(removal);
        }
    }
    if removals.is_empty() {
        base.remove("extra_args_remove");
    } else {
        base.insert(string_value("extra_args_remove"), string_sequence(removals));
    }

    for (key, value) in overlay {
        if matches!(key.as_str(), Some("extra_args" | "extra_args_remove")) {
            continue;
        }
        if let Some(existing) = base.get_mut(&key) {
            if existing.is_mapping() && value.is_mapping() {
                let previous = std::mem::replace(existing, Value::Null);
                *existing = merge_value(previous, value);
            } else {
                *existing = value;
            }
        } else {
            base.insert(key, value);
        }
    }

    base
}

fn merge_value(base: Value, overlay: Value) -> Value {
    match (base, overlay) {
        (Value::Mapping(base), Value::Mapping(overlay)) => {
            Value::Mapping(merge_mappings(base, overlay))
        }
        (_, overlay) => overlay,
    }
}

fn string_value(value: &str) -> Value {
    Value::String(value.to_string())
}

fn string_sequence(values: Vec<String>) -> Value {
    Value::Sequence(values.into_iter().map(Value::String).collect())
}

/// Convert a YAML list (or scalar) of scalars into strings.
fn string_list(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::Sequence(items)) => items.iter().filter_map(scalar_to_string).collect(),
        Some(scalar) => scalar_to_string(scalar).into_iter().collect(),
        None => Vec::new(),
    }
}

fn scalar_to_string(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Bool(flag) => Some(flag.to_string()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

fn is_flag_token(argument: &str) -> bool {
    argument.starts_with('-') && argument.len() > 1 && argument.parse::<f64>().is_err()
}

fn flag_identity(flag: &str) -> &str {
    flag.split_once('=').map_or(flag, |(name, _)| name)
}

/// Split a flat argv list into groups of `(flag, values)`.
fn split_flag_groups(args: &[String]) -> Vec<(String, Vec<String>)> {
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    for argument in args {
        if groups.is_empty() || is_flag_token(argument) {
            groups.push((argument.clone(), Vec::new()));
        } else if let Some(group) = groups.last_mut() {
            group.1.push(argument.clone());
        }
    }
    groups
}

fn push_group(target: &mut Vec<String>, flag: &str, values: &[String]) {
    target.push(flag.to_string());
    target.extend(values.iter().cloned());
}

/// Remove every group whose flag name matches an entry in `removals`.
fn remove_flag_groups(args: &mut Vec<String>, removals: &[String]) {
    if removals.is_empty() {
        return;
    }
    let groups = split_flag_groups(args);
    *args = groups
        .into_iter()
        .filter(|(flag, _)| {
            let name = flag_identity(flag);
            !removals.iter().any(|removal| removal == name)
        })
        .flat_map(|(flag, values)| {
            let mut group = vec![flag];
            group.extend(values);
            group
        })
        .collect();
}

/// Overlay child flag groups onto inherited arguments.
///
/// A child flag replaces inherited occurrences in place; repeated child flags
/// (for example multiple `--lora` entries) are preserved. Flags that only occur
/// in the child are appended in child order.
fn overlay_flag_groups(parent: &[String], child: &[String]) -> Vec<String> {
    let parent_groups = split_flag_groups(parent);
    let child_groups = split_flag_groups(child);
    let mut result = Vec::new();
    let mut emitted: HashSet<&str> = HashSet::new();

    for (parent_flag, parent_values) in &parent_groups {
        let identity = flag_identity(parent_flag);
        let replacements: Vec<_> = child_groups
            .iter()
            .filter(|(flag, _)| flag_identity(flag) == identity)
            .collect();

        if replacements.is_empty() {
            push_group(&mut result, parent_flag, parent_values);
        } else if emitted.insert(identity) {
            for (flag, values) in replacements {
                push_group(&mut result, flag, values);
            }
        }
    }

    for (flag, values) in &child_groups {
        if parent_groups
            .iter()
            .any(|(parent_flag, _)| flag_identity(parent_flag) == flag_identity(flag))
        {
            continue;
        }
        push_group(&mut result, flag, values);
    }

    result
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::fs;

    fn write(path: &Path, contents: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, contents).unwrap();
    }

    fn load(path: &Path) -> LoadedProfile {
        LoadedProfile::load(path, BaseLayer::Auto).expect("profile should load")
    }

    #[test]
    fn discovers_sibling_base_yaml() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
            &tmp.path().join("base.yaml"),
            "paths:\n  models_dir: /models\ncompute:\n  device: gpu0\n  mlock: false\n",
        );
        write(
            &tmp.path().join("model.yaml"),
            "compute:\n  device: gpu1\npaths:\n  model: org/model.gguf\n",
        );

        let loaded = load(&tmp.path().join("model.yaml"));
        assert_eq!(loaded.sources.len(), 2);
        assert_eq!(
            loaded.profile.paths.models_dir,
            Some(PathBuf::from("/models"))
        );
        assert_eq!(loaded.profile.compute.device.as_deref(), Some("gpu1"));
        assert_eq!(loaded.profile.compute.mlock, Some(false));
        assert_eq!(
            loaded.profile.paths.model.as_deref(),
            Some("org/model.gguf")
        );
    }

    #[test]
    fn explicit_extends_overrides_discovery() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(&tmp.path().join("base.yaml"), "compute:\n  device: gpu0\n");
        write(
            &tmp.path().join("shared/other.yaml"),
            "compute:\n  device: gpu1\n  mlock: false\n",
        );
        write(
            &tmp.path().join("model.yaml"),
            "extends: shared/other.yaml\ncompute:\n  gpu_layers: 40\n",
        );

        let loaded = load(&tmp.path().join("model.yaml"));
        assert_eq!(loaded.profile.compute.device.as_deref(), Some("gpu1"));
        assert_eq!(loaded.profile.compute.mlock, Some(false));
        assert_eq!(
            loaded.profile.compute.gpu_layers,
            Some(super::super::GpuLayers::Count(40))
        );
        assert!(
            !loaded
                .sources
                .iter()
                .any(|path| path.ends_with("base.yaml"))
        );
    }

    #[test]
    fn extends_list_layers_left_to_right() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
            &tmp.path().join("a.yaml"),
            "compute:\n  device: gpu0\n  mlock: true\n",
        );
        write(&tmp.path().join("b.yaml"), "compute:\n  device: gpu1\n");
        write(
            &tmp.path().join("model.yaml"),
            "extends: [a.yaml, b.yaml]\ninference:\n  context_size: 4096\n",
        );

        let loaded = load(&tmp.path().join("model.yaml"));
        assert_eq!(loaded.profile.compute.device.as_deref(), Some("gpu1"));
        assert_eq!(loaded.profile.compute.mlock, Some(true));
        assert_eq!(loaded.profile.inference.context_size, Some(4096));
    }

    #[test]
    fn empty_extends_disables_discovery() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(&tmp.path().join("base.yaml"), "compute:\n  device: gpu0\n");
        write(&tmp.path().join("model.yaml"), "extends: []\n");
        let loaded = load(&tmp.path().join("model.yaml"));
        assert_eq!(loaded.sources.len(), 1);
        assert_eq!(loaded.profile.compute.device, None);
    }

    #[test]
    fn detects_inheritance_cycles() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(&tmp.path().join("a.yaml"), "extends: b.yaml\n");
        write(&tmp.path().join("b.yaml"), "extends: a.yaml\n");
        let error = LoadedProfile::load(&tmp.path().join("a.yaml"), BaseLayer::Auto)
            .expect_err("cycle should fail")
            .to_string();
        assert!(error.contains("cycle"), "{error}");
    }

    #[test]
    fn merges_extra_args_by_flag() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
            &tmp.path().join("base.yaml"),
            "extra_args:\n  - --cache-type-k\n  - q8_0\n  - --cache-type-v\n  - q8_0\n  - --jinja\n  - --parallel\n  - '1'\n",
        );
        write(
            &tmp.path().join("model.yaml"),
            "extra_args:\n  - --cache-type-k\n  - q4_0\n  - --ubatch-size\n  - '512'\n",
        );

        let loaded = load(&tmp.path().join("model.yaml"));
        let args = loaded.profile.extra_args;
        assert_eq!(
            args,
            [
                "--cache-type-k",
                "q4_0",
                "--cache-type-v",
                "q8_0",
                "--jinja",
                "--parallel",
                "1",
                "--ubatch-size",
                "512",
            ]
        );
    }

    #[test]
    fn extra_args_remove_drops_inherited_flags() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
            &tmp.path().join("base.yaml"),
            "extra_args:\n  - --fit\n  - 'on'\n  - --fit-target\n  - '768'\n  - --jinja\n",
        );
        write(
            &tmp.path().join("model.yaml"),
            "extra_args_remove: [--fit, --fit-target]\n",
        );

        let loaded = load(&tmp.path().join("model.yaml"));
        assert_eq!(loaded.profile.extra_args, ["--jinja"]);
    }

    #[test]
    fn repeated_child_flags_are_preserved() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(&tmp.path().join("base.yaml"), "extra_args:\n  - --jinja\n");
        write(
            &tmp.path().join("model.yaml"),
            "extra_args:\n  - --lora\n  - a.gguf\n  - --lora\n  - b.gguf\n",
        );

        let loaded = load(&tmp.path().join("model.yaml"));
        assert_eq!(
            loaded.profile.extra_args,
            ["--jinja", "--lora", "a.gguf", "--lora", "b.gguf"]
        );
    }

    #[test]
    fn rebases_paths_per_layer() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
            &tmp.path().join("config/base.yaml"),
            "paths:\n  models_dir: ../models\nprompt:\n  system_file: ../prompt.txt\n",
        );
        write(
            &tmp.path().join("config/model.yaml"),
            "extends: base.yaml\npaths:\n  bin_dir: ../bin\n",
        );

        let loaded = load(&tmp.path().join("config/model.yaml"));
        assert_eq!(
            loaded.profile.paths.models_dir,
            Some(tmp.path().join("models"))
        );
        assert_eq!(loaded.profile.paths.bin_dir, Some(tmp.path().join("bin")));
        assert_eq!(
            loaded.profile.prompt.system_file,
            Some(tmp.path().join("prompt.txt"))
        );
    }

    #[test]
    fn null_clears_inherited_scalar() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
            &tmp.path().join("base.yaml"),
            "engine:\n  load_mode: mmap+mlock\n  fit: true\n",
        );
        write(
            &tmp.path().join("model.yaml"),
            "engine:\n  load_mode: null\n  fit: null\n",
        );
        let loaded = load(&tmp.path().join("model.yaml"));
        assert_eq!(loaded.profile.engine.load_mode, None);
        assert_eq!(loaded.profile.engine.fit, None);
    }

    #[test]
    fn disabled_base_layer_skips_discovery() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(&tmp.path().join("base.yaml"), "compute:\n  device: gpu0\n");
        write(&tmp.path().join("model.yaml"), "compute:\n  mlock: false\n");
        let loaded =
            LoadedProfile::load(&tmp.path().join("model.yaml"), BaseLayer::Disabled).unwrap();
        assert_eq!(loaded.sources.len(), 1);
        assert_eq!(loaded.profile.compute.device, None);
    }

    #[test]
    fn merged_yaml_round_trips() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(&tmp.path().join("base.yaml"), "compute:\n  device: gpu0\n");
        write(&tmp.path().join("model.yaml"), "compute:\n  mlock: false\n");
        let rendered = load(&tmp.path().join("model.yaml")).merged_yaml().unwrap();
        assert!(rendered.contains("device: gpu0"));
        assert!(rendered.contains("mlock: false"));
    }

    #[test]
    fn relative_extra_args_values_are_not_rebased() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
            &tmp.path().join("base.yaml"),
            "extra_args:\n  - --model-draft\n  - org/draft.gguf\n",
        );
        write(
            &tmp.path().join("model.yaml"),
            "paths:\n  models_dir: /models\n",
        );
        let loaded = load(&tmp.path().join("model.yaml"));
        assert_eq!(loaded.profile.extra_args[1], "org/draft.gguf");
    }

    #[test]
    fn merges_env_map_and_allows_null_override() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
            &tmp.path().join("base.yaml"),
            "env:\n  KEEP: base\n  OVERRIDE: old\n  DROP: bye\n",
        );
        write(
            &tmp.path().join("model.yaml"),
            "env:\n  OVERRIDE: new\n  DROP: null\n  ADDED: yes\n",
        );
        let loaded = load(&tmp.path().join("model.yaml"));
        assert_eq!(
            loaded.profile.env.get("KEEP").and_then(|v| v.as_deref()),
            Some("base")
        );
        assert_eq!(
            loaded
                .profile
                .env
                .get("OVERRIDE")
                .and_then(|v| v.as_deref()),
            Some("new")
        );
        assert_eq!(
            loaded.profile.env.get("ADDED").and_then(|v| v.as_deref()),
            Some("yes")
        );
        assert_eq!(loaded.profile.env.get("DROP"), Some(&None));
    }
}
