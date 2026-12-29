//! YAML execution profiles.
//!
//! A profile is an overlay applied on top of environment-derived defaults.
//! Profiles may inherit from a shared `base.yaml`; see
//! [`super::layers`] for discovery and merge semantics.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::Deserialize;

use super::resolve::resolve_model_path;
use super::{ChatTemplate, ComputeDevice, Config, GpuLayers, LoraAdapter};

/// Partial configuration loaded from a YAML execution profile.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExecutionProfile {
    /// Legacy top-level model path or spec. Prefer `paths.model`.
    pub model: Option<String>,
    /// Legacy top-level system prompt. Prefer `prompt.system`.
    pub system_prompt: Option<String>,
    pub paths: PathsProfile,
    pub compute: ComputeProfile,
    pub inference: InferenceProfile,
    pub server: ServerProfile,
    pub prompt: PromptProfile,
    pub sampling: SamplingProfile,
    /// Typed llama.cpp tuning flags.
    pub engine: EngineProfile,
    pub speculative: SpeculativeProfile,
    pub vision: VisionProfile,
    /// LoRA adapters attached at launch.
    pub lora: Vec<LoraProfile>,
    /// Additional arguments passed directly to both llama-cli and llama-server.
    pub extra_args: Vec<String>,
    /// Flags removed from inherited `extra_args` (applied while layering).
    pub extra_args_remove: Vec<String>,
    /// Environment variables passed to child `llama-server` and `llama-cli` processes.
    ///
    /// Set a value to `null` in a child profile to clear an inherited variable.
    pub env: BTreeMap<String, Option<String>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PathsProfile {
    pub bin_dir: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub model_dir: Option<PathBuf>,
    /// Model path or spec resolved against `paths.models_dir`.
    ///
    /// Accepts `org/repo/file.gguf`, `org/repo:QUANT`, a bare filename, or an
    /// absolute path. Prefer this over `model_dir` + `model_file`.
    pub model: Option<String>,
    pub model_file: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ComputeProfile {
    pub device: Option<String>,
    pub gpu_layers: Option<GpuLayers>,
    pub tensor_split: Option<String>,
    pub main_gpu: Option<u32>,
    pub flash_attention: Option<bool>,
    pub mlock: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InferenceProfile {
    pub context_size: Option<u32>,
    pub batch_size: Option<u32>,
    pub threads: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerProfile {
    pub host: Option<String>,
    pub port: Option<u16>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PromptProfile {
    pub system: Option<String>,
    pub system_file: Option<PathBuf>,
    pub chat_template: Option<String>,
    pub chat_template_file: Option<PathBuf>,
    pub stop: Option<Vec<String>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingProfile {
    pub temperature: Option<f32>,
    pub max_tokens: Option<i32>,
    pub context_overflow: Option<String>,
    pub top_k: Option<i32>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
}

/// Typed replacements for flags that used to be repeated in `extra_args`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineProfile {
    pub load_mode: Option<String>,
    pub split_mode: Option<String>,
    pub ubatch_size: Option<u32>,
    pub batch_threads: Option<u32>,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    pub parallel: Option<u32>,
    pub reasoning: Option<String>,
    pub jinja: Option<bool>,
    pub fit: Option<bool>,
    pub fit_target: Option<u32>,
    pub cache_ram: Option<i32>,
    pub n_cpu_moe: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpeculativeProfile {
    #[serde(rename = "type")]
    pub spec_type: Option<String>,
    /// Draft model path or spec, resolved against `paths.models_dir`.
    pub model: Option<String>,
    pub draft_max: Option<u32>,
    pub draft_p_min: Option<f32>,
    pub draft_cache_type_k: Option<String>,
    pub draft_cache_type_v: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionProfile {
    /// Multimodal projector path or spec, resolved against `paths.models_dir`.
    pub projector: Option<String>,
    pub offload: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoraProfile {
    /// Adapter path or spec, resolved against `paths.models_dir`.
    pub path: String,
    pub scale: Option<f32>,
}

impl ExecutionProfile {
    /// Overlay this profile onto environment-derived application configuration.
    ///
    /// Returns the resolved model path, when the profile selects one.
    pub fn apply(&self, config: &mut Config) -> anyhow::Result<Option<String>> {
        if let Some(path) = &self.paths.bin_dir {
            config.bin_dir = Some(path.clone());
        }
        if let Some(path) = &self.paths.models_dir {
            config.models_dir.clone_from(path);
        }

        let selected_dir = self.paths.model_dir.as_deref();
        let profile_model = self.resolve_main_model(config.models_dir.as_path(), selected_dir)?;

        if let Some(device) = &self.compute.device {
            config.device = device
                .parse::<ComputeDevice>()
                .map_err(|error| anyhow::anyhow!("invalid compute.device: {error}"))?;
        }
        assign(&mut config.gpu_layers, self.compute.gpu_layers);
        if let Some(value) = &self.compute.tensor_split {
            config.tensor_split = Some(value.clone());
        }
        if let Some(value) = self.compute.main_gpu {
            config.main_gpu = Some(value);
        }
        assign(&mut config.flash_attn, self.compute.flash_attention);
        assign(&mut config.mlock, self.compute.mlock);

        assign(&mut config.ctx_size, self.inference.context_size);
        assign(&mut config.batch_size, self.inference.batch_size);
        assign(&mut config.threads, self.inference.threads);

        if let Some(value) = &self.server.host {
            config.host.clone_from(value);
        }
        assign(&mut config.port, self.server.port);

        if let Some(path) = &self.prompt.system_file {
            config.system_prompt = read_profile_file(path, "prompt.system_file")?;
        } else if let Some(value) = self.prompt.system.as_ref().or(self.system_prompt.as_ref()) {
            config.system_prompt.clone_from(value);
        }
        if let Some(path) = &self.prompt.chat_template_file {
            if !path.is_file() {
                anyhow::bail!(
                    "prompt.chat_template_file does not exist: {}",
                    path.display()
                );
            }
            config.chat_template = Some(ChatTemplate::File(path.clone()));
        } else if let Some(value) = &self.prompt.chat_template {
            config.chat_template = Some(ChatTemplate::Value(value.clone()));
        }
        if let Some(value) = &self.prompt.stop {
            config.stop.clone_from(value);
        }

        assign_some(&mut config.temperature, self.sampling.temperature);
        assign_some(&mut config.max_tokens, self.sampling.max_tokens);
        if let Some(value) = &self.sampling.context_overflow {
            if !matches!(value.as_str(), "shift" | "stop") {
                anyhow::bail!("sampling.context_overflow must be 'shift' or 'stop'");
            }
            config.ctx_overflow.clone_from(value);
        }
        assign_some(&mut config.top_k, self.sampling.top_k);
        assign_some(&mut config.repeat_penalty, self.sampling.repeat_penalty);
        assign_some(&mut config.presence_penalty, self.sampling.presence_penalty);
        assign_some(&mut config.top_p, self.sampling.top_p);
        assign_some(&mut config.min_p, self.sampling.min_p);

        self.apply_engine(config, selected_dir)?;

        config.extra_args.extend(resolve_model_file_args(
            &config.models_dir,
            selected_dir,
            &self.extra_args,
        )?);
        for (key, value) in &self.env {
            if key.is_empty() || key.contains('=') || key.contains('\0') {
                anyhow::bail!("invalid env variable name: {key:?}");
            }
            match value {
                Some(val) => {
                    if val.contains('\0') {
                        anyhow::bail!("env variable '{key}' contains a NUL byte");
                    }
                    config.env.insert(key.clone(), val.clone());
                }
                None => {
                    config.env.remove(key);
                }
            }
        }
        Ok(profile_model)
    }

    /// Resolve the main model selected by `paths.model`, legacy `model`, or
    /// `paths.model_dir` + `paths.model_file`.
    fn resolve_main_model(
        &self,
        models_dir: &Path,
        selected_dir: Option<&Path>,
    ) -> anyhow::Result<Option<String>> {
        let model = self.paths.model.as_deref().or(self.model.as_deref());

        if model.is_some() && self.paths.model_file.is_some() {
            anyhow::bail!("use either paths.model or paths.model_file, not both");
        }
        if model.is_none() && self.paths.model_dir.is_some() && self.paths.model_file.is_none() {
            anyhow::bail!("paths.model_dir requires paths.model or paths.model_file");
        }

        if let Some(input) = model {
            let path = resolve_model_input(models_dir, selected_dir, input)
                .with_context(|| format!("could not resolve paths.model '{input}'"))?;
            return Ok(Some(path.to_string_lossy().into_owned()));
        }

        let Some(file) = &self.paths.model_file else {
            return Ok(None);
        };
        let filename = Path::new(file);
        if file.is_empty() || filename.file_name() != Some(filename.as_os_str()) {
            anyhow::bail!("paths.model_file must be a filename, not a path");
        }
        let dir = selected_dir.unwrap_or(models_dir);
        let path = dir.join(filename);
        if !path.is_file() {
            anyhow::bail!("paths.model_file does not exist: {}", path.display());
        }
        Ok(Some(path.canonicalize()?.to_string_lossy().into_owned()))
    }

    fn apply_engine(&self, config: &mut Config, selected_dir: Option<&Path>) -> anyhow::Result<()> {
        let engine = &mut config.engine;
        assign_clone(&mut engine.load_mode, self.engine.load_mode.as_deref());
        assign_clone(&mut engine.split_mode, self.engine.split_mode.as_deref());
        assign_some(&mut engine.ubatch_size, self.engine.ubatch_size);
        assign_some(&mut engine.batch_threads, self.engine.batch_threads);
        assign_clone(
            &mut engine.cache_type_k,
            self.engine.cache_type_k.as_deref(),
        );
        assign_clone(
            &mut engine.cache_type_v,
            self.engine.cache_type_v.as_deref(),
        );
        assign_some(&mut engine.parallel, self.engine.parallel);
        assign_clone(&mut engine.reasoning, self.engine.reasoning.as_deref());
        if let Some(jinja) = self.engine.jinja {
            engine.jinja = Some(jinja);
        }
        if let Some(fit) = self.engine.fit {
            engine.fit = Some(fit);
        }
        assign_some(&mut engine.fit_target, self.engine.fit_target);
        assign_some(&mut engine.cache_ram, self.engine.cache_ram);
        assign_some(&mut engine.n_cpu_moe, self.engine.n_cpu_moe);

        let speculative = &mut engine.speculative;
        assign_clone(
            &mut speculative.spec_type,
            self.speculative.spec_type.as_deref(),
        );
        assign_some(&mut speculative.draft_max, self.speculative.draft_max);
        assign_some(&mut speculative.draft_p_min, self.speculative.draft_p_min);
        assign_clone(
            &mut speculative.draft_cache_type_k,
            self.speculative.draft_cache_type_k.as_deref(),
        );
        assign_clone(
            &mut speculative.draft_cache_type_v,
            self.speculative.draft_cache_type_v.as_deref(),
        );
        if let Some(model) = &self.speculative.model {
            speculative.model = Some(resolve_model_input(
                &config.models_dir,
                selected_dir,
                model,
            )?);
        }

        let vision = &mut engine.vision;
        if let Some(projector) = &self.vision.projector {
            vision.projector = Some(resolve_model_input(
                &config.models_dir,
                selected_dir,
                projector,
            )?);
        }
        if let Some(offload) = self.vision.offload {
            vision.offload = Some(offload);
        }

        let mut adapters = Vec::with_capacity(self.lora.len());
        for adapter in &self.lora {
            let path = resolve_model_input(&config.models_dir, selected_dir, &adapter.path)
                .with_context(|| format!("could not resolve lora adapter '{}'", adapter.path))?;
            adapters.push(LoraAdapter {
                path,
                scale: adapter.scale,
            });
        }
        engine.lora = adapters;

        Ok(())
    }
}

/// Resolve a model path or spec to an absolute file path.
///
/// Bare filenames prefer `model_dir`; everything else resolves through
/// [`resolve_model_path`] against `models_dir`. Absolute paths are accepted
/// as-is but must exist.
fn resolve_model_input(
    models_dir: &Path,
    selected_dir: Option<&Path>,
    input: &str,
) -> anyhow::Result<PathBuf> {
    let path = Path::new(input);
    if path.is_absolute() {
        if !path.is_file() {
            anyhow::bail!("model file does not exist: {}", path.display());
        }
        return Ok(path.canonicalize()?);
    }

    if path.components().count() == 1
        && let Some(dir) = selected_dir
    {
        let candidate = dir.join(path);
        if candidate.is_file() {
            return Ok(candidate.canonicalize()?);
        }
    }

    let resolved = resolve_model_path(models_dir, input)
        .with_context(|| format!("could not resolve model '{input}'"))?;
    Ok(resolved.canonicalize()?)
}

/// Resolve companion model files before passing them through to llama.cpp.
fn resolve_model_file_args(
    models_dir: &Path,
    selected_dir: Option<&Path>,
    args: &[String],
) -> anyhow::Result<Vec<String>> {
    let mut resolved = args.to_vec();
    let mut index = 0;
    while index < resolved.len() {
        let flag = resolved[index].clone();
        if matches!(
            flag.as_str(),
            "--model-draft" | "--draft-model" | "--mmproj"
        ) {
            let value = resolved
                .get(index + 1)
                .cloned()
                .filter(|value| !value.is_empty() && !value.starts_with('-'))
                .ok_or_else(|| anyhow::anyhow!("extra_args: {flag} requires a model path"))?;
            let path = resolve_model_input(models_dir, selected_dir, &value)
                .with_context(|| format!("extra_args: could not resolve {flag} value {value}"))?;
            resolved[index + 1] = path.to_string_lossy().into_owned();
        }
        index += 1;
    }
    Ok(resolved)
}

fn assign<T>(target: &mut T, value: Option<T>) {
    if let Some(value) = value {
        *target = value;
    }
}

fn assign_some<T>(target: &mut Option<T>, value: Option<T>) {
    if let Some(value) = value {
        *target = Some(value);
    }
}

fn assign_clone(target: &mut Option<String>, value: Option<&str>) {
    if let Some(value) = value {
        *target = Some(value.to_string());
    }
}

fn read_profile_file(path: &Path, field: &str) -> anyhow::Result<String> {
    std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {field} {}", path.display()))
        .map(|contents| contents.trim().to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::fs;

    fn profile(yaml: &str) -> ExecutionProfile {
        serde_yaml_ng::from_str(yaml).expect("profile should parse")
    }

    fn config() -> Config {
        Config::from_env()
    }

    #[test]
    fn loads_and_applies_complete_profile() {
        let _env = crate::test_support::lock_env();
        let yaml = r#"
compute:
  device: gpu1
  gpu_layers: 80
  tensor_split: 1,2
  main_gpu: 1
  flash_attention: false
  mlock: false
inference:
  context_size: 65536
  batch_size: 4096
  threads: 12
server:
  host: 0.0.0.0
  port: 9090
prompt:
  system: Be concise.
  stop: ["<end>", "STOP"]
sampling:
  temperature: 0.6
  max_tokens: 1024
  context_overflow: stop
  top_k: 20
  repeat_penalty: 1.1
  presence_penalty: 0.2
  top_p: 0.95
  min_p: 0.05
engine:
  load_mode: mmap+mlock
  split_mode: layer
  ubatch_size: 512
  batch_threads: 16
  cache_type_k: q4_0
  cache_type_v: q4_0
  parallel: 1
  reasoning: "off"
  jinja: true
  fit: true
  fit_target: 768
  cache_ram: 2048
  n_cpu_moe: 28
extra_args:
  - --cache-type-k
  - q8_0
"#;
        let mut config = config();
        let model = profile(yaml).apply(&mut config).unwrap();

        assert_eq!(model, None);
        assert_eq!(config.device, ComputeDevice::Devices("CUDA1".to_string()));
        assert_eq!(config.gpu_layers, GpuLayers::Count(80));
        assert_eq!(config.tensor_split.as_deref(), Some("1,2"));
        assert_eq!(config.main_gpu, Some(1));
        assert!(!config.flash_attn);
        assert!(!config.mlock);
        assert_eq!(config.ctx_size, 65536);
        assert_eq!(config.batch_size, 4096);
        assert_eq!(config.threads, 12);
        assert_eq!(config.host, "0.0.0.0");
        assert_eq!(config.port, 9090);
        assert_eq!(config.system_prompt, "Be concise.");
        assert_eq!(config.stop, ["<end>", "STOP"]);
        assert_eq!(config.temperature, Some(0.6));
        assert_eq!(config.max_tokens, Some(1024));
        assert_eq!(config.ctx_overflow, "stop");
        assert_eq!(config.engine.load_mode.as_deref(), Some("mmap+mlock"));
        assert_eq!(config.engine.split_mode.as_deref(), Some("layer"));
        assert_eq!(config.engine.ubatch_size, Some(512));
        assert_eq!(config.engine.batch_threads, Some(16));
        assert_eq!(config.engine.cache_type_k.as_deref(), Some("q4_0"));
        assert_eq!(config.engine.cache_type_v.as_deref(), Some("q4_0"));
        assert_eq!(config.engine.parallel, Some(1));
        assert_eq!(config.engine.reasoning.as_deref(), Some("off"));
        assert_eq!(config.engine.jinja, Some(true));
        assert_eq!(config.engine.fit, Some(true));
        assert_eq!(config.engine.fit_target, Some(768));
        assert_eq!(config.engine.cache_ram, Some(2048));
        assert_eq!(config.engine.n_cpu_moe, Some(28));
        assert_eq!(config.extra_args, ["--cache-type-k", "q8_0"]);
    }

    #[test]
    fn accepts_legacy_top_level_model_and_system_prompt() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::TempDir::new().unwrap();
        let model = tmp.path().join("org/repo/model.gguf");
        fs::create_dir_all(model.parent().unwrap()).unwrap();
        fs::write(&model, b"model").unwrap();

        let yaml = format!(
            "model: {}\nsystem_prompt: legacy prompt\npaths:\n  models_dir: {}\n",
            model.display(),
            tmp.path().display()
        );
        let mut config = config();
        let resolved = profile(&yaml).apply(&mut config).unwrap();

        assert_eq!(
            resolved.unwrap(),
            model.canonicalize().unwrap().to_string_lossy()
        );
        assert_eq!(config.system_prompt, "legacy prompt");
    }

    #[test]
    fn paths_model_resolves_against_models_dir() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::TempDir::new().unwrap();
        let model = tmp.path().join("unsloth/foo/model-Q4_K_M.gguf");
        fs::create_dir_all(model.parent().unwrap()).unwrap();
        fs::write(&model, b"model").unwrap();

        let yaml = "paths:\n  model: unsloth/foo/model-Q4_K_M.gguf\n";
        let mut config = config();
        config.models_dir = tmp.path().to_path_buf();
        let resolved = profile(yaml).apply(&mut config).unwrap();

        assert_eq!(
            resolved.unwrap(),
            model.canonicalize().unwrap().to_string_lossy()
        );
    }

    #[test]
    fn paths_model_accepts_spec_and_bare_filename() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::TempDir::new().unwrap();
        let repo = tmp.path().join("org/repo-GGUF");
        fs::create_dir_all(&repo).unwrap();
        fs::write(repo.join("repo-Q4_K_M.gguf"), b"model").unwrap();

        let mut config = config();
        config.models_dir = tmp.path().to_path_buf();
        let resolved = profile("paths:\n  model: org/repo-GGUF:Q4_K_M\n")
            .apply(&mut config)
            .unwrap();
        assert_eq!(
            resolved.unwrap(),
            repo.join("repo-Q4_K_M.gguf")
                .canonicalize()
                .unwrap()
                .to_string_lossy()
        );

        let resolved = profile("paths:\n  model: repo-Q4_K_M.gguf\n")
            .apply(&mut config)
            .unwrap();
        assert!(resolved.unwrap().ends_with("repo-Q4_K_M.gguf"));
    }

    #[test]
    fn resolves_speculative_vision_and_lora_assets() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::TempDir::new().unwrap();
        for relative in [
            "org/main.gguf",
            "org/draft.gguf",
            "org/mmproj.gguf",
            "org/adapter.gguf",
        ] {
            let path = tmp.path().join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"asset").unwrap();
        }

        let yaml = r"
paths:
  model: org/main.gguf
speculative:
  type: draft-mtp
  model: org/draft.gguf
  draft_max: 2
  draft_p_min: 0.0
  draft_cache_type_k: q4_0
  draft_cache_type_v: q4_0
vision:
  projector: org/mmproj.gguf
  offload: false
lora:
  - path: org/adapter.gguf
    scale: 0.5
";
        let mut config = config();
        config.models_dir = tmp.path().to_path_buf();
        profile(yaml).apply(&mut config).unwrap();

        assert_eq!(
            config.engine.speculative.model.as_deref(),
            Some(
                tmp.path()
                    .join("org/draft.gguf")
                    .canonicalize()
                    .unwrap()
                    .as_path()
            )
        );
        assert_eq!(
            config.engine.speculative.spec_type.as_deref(),
            Some("draft-mtp")
        );
        assert_eq!(config.engine.speculative.draft_max, Some(2));
        assert_eq!(config.engine.speculative.draft_p_min, Some(0.0));
        assert_eq!(
            config.engine.vision.projector.as_deref(),
            Some(
                tmp.path()
                    .join("org/mmproj.gguf")
                    .canonicalize()
                    .unwrap()
                    .as_path()
            )
        );
        assert_eq!(config.engine.vision.offload, Some(false));
        assert_eq!(config.engine.lora.len(), 1);
        assert_eq!(config.engine.lora[0].scale, Some(0.5));
    }

    #[test]
    fn draft_and_projector_extra_args_resolve_before_launch() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::TempDir::new().unwrap();
        let repo = tmp.path().join("org/long-repo-name");
        fs::create_dir_all(&repo).unwrap();
        fs::write(repo.join("mtp-model.gguf"), b"draft").unwrap();
        fs::write(repo.join("mmproj.gguf"), b"proj").unwrap();

        let yaml = format!(
            "paths:\n  models_dir: {}\nextra_args:\n  - --model-draft\n  - mtp-model.gguf\n  - --mmproj\n  - org/long-repo-name/mmproj.gguf\n  - --spec-type\n  - draft-mtp\n",
            tmp.path().display()
        );
        let mut config = config();
        profile(&yaml).apply(&mut config).unwrap();

        let draft = repo.join("mtp-model.gguf").canonicalize().unwrap();
        let projector = repo.join("mmproj.gguf").canonicalize().unwrap();
        assert_eq!(
            config.extra_args,
            [
                "--model-draft",
                &draft.to_string_lossy(),
                "--mmproj",
                &projector.to_string_lossy(),
                "--spec-type",
                "draft-mtp",
            ]
        );
    }

    #[test]
    fn missing_assets_fail_before_launch() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::TempDir::new().unwrap();
        let mut config = config();
        config.models_dir = tmp.path().to_path_buf();

        let error = profile("speculative:\n  model: missing.gguf\n")
            .apply(&mut config)
            .unwrap_err()
            .to_string();
        assert!(error.contains("missing.gguf"));

        let error = profile("vision:\n  projector: missing.gguf\n")
            .apply(&mut config)
            .unwrap_err()
            .to_string();
        assert!(error.contains("missing.gguf"));

        let error = profile("paths:\n  model: missing.gguf\n")
            .apply(&mut config)
            .unwrap_err()
            .to_string();
        assert!(error.contains("missing.gguf"));
    }

    #[test]
    fn rejects_unknown_keys() {
        let _env = crate::test_support::lock_env();
        let error = serde_yaml_ng::from_str::<ExecutionProfile>("gpu_layerz: 99")
            .expect_err("unknown field should fail");
        assert!(error.to_string().contains("unknown field"));
    }

    #[test]
    fn rejects_conflicting_or_incomplete_model_paths() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::TempDir::new().unwrap();
        for yaml in [
            "paths:\n  model_dir: org/repo\n",
            "paths:\n  model_file: ../outside.gguf\n",
            "paths:\n  model: org/main.gguf\n  model_file: main.gguf\n",
        ] {
            let mut config = config();
            config.models_dir = tmp.path().to_path_buf();
            assert!(profile(yaml).apply(&mut config).is_err(), "{yaml}");
        }
    }

    #[test]
    fn model_dir_selects_main_and_draft_files() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::TempDir::new().unwrap();
        let repo = tmp.path().join("models/org/long-repo-name");
        fs::create_dir_all(&repo).unwrap();
        let main = repo.join("main.gguf");
        let draft = repo.join("draft.gguf");
        fs::write(&main, b"main").unwrap();
        fs::write(&draft, b"draft").unwrap();

        let yaml = format!(
            "paths:\n  model_dir: {}\n  model_file: main.gguf\nextra_args:\n  - --model-draft\n  - draft.gguf\n",
            repo.display()
        );
        let mut config = config();
        let model = profile(&yaml).apply(&mut config).unwrap();
        assert_eq!(model.unwrap(), main.to_string_lossy());
        assert_eq!(config.extra_args[1], draft.to_string_lossy());
    }

    #[test]
    fn validates_context_overflow() {
        let _env = crate::test_support::lock_env();
        assert!(
            profile("sampling:\n  context_overflow: wrap\n")
                .apply(&mut config())
                .is_err()
        );
    }

    #[test]
    fn applies_env_and_clears_null_entries() {
        let _env = crate::test_support::lock_env();
        let mut config = config();
        config
            .env
            .insert("INHERITED".to_string(), "old".to_string());

        let yaml = r#"
env:
  QWEN4_LOOP_ADAPTER: /models/qwen4_loop_adapter_v2.2.bin
  QWEN4_ANTI_SPIRAL: "1"
  INHERITED: null
"#;
        profile(yaml).apply(&mut config).unwrap();

        assert_eq!(
            config.env.get("QWEN4_LOOP_ADAPTER").map(String::as_str),
            Some("/models/qwen4_loop_adapter_v2.2.bin")
        );
        assert_eq!(
            config.env.get("QWEN4_ANTI_SPIRAL").map(String::as_str),
            Some("1")
        );
        assert!(!config.env.contains_key("INHERITED"));
    }

    #[test]
    fn rejects_invalid_env_keys() {
        let _env = crate::test_support::lock_env();
        for yaml in ["env:\n  '': val\n", "env:\n  'BAD=KEY': val\n"] {
            assert!(profile(yaml).apply(&mut config()).is_err(), "{yaml}");
        }
    }
}
