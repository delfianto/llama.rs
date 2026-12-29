pub mod layers;
pub mod resolve;
pub mod yaml;

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use crate::error::LlamaError;

pub use layers::{BaseLayer, LoadedProfile};

/// Resolved chat template source.
#[derive(Debug, Clone)]
pub enum ChatTemplate {
    /// Pass as `--chat-template-file <path>` (file verified to exist).
    File(PathBuf),
    /// Pass as `--chat-template <value>`.
    Value(String),
}

// llama.cpp parses its environment before argv. Clear placement variables for
// CPU children so inherited device names and cumulative buffer overrides cannot win.
pub(crate) const CPU_PLACEMENT_ENV: &[&str] = &[
    "LLAMA_ARG_DEVICE",
    "LLAMA_ARG_RPC",
    "LLAMA_ARG_N_GPU_LAYERS",
    "LLAMA_ARG_SPLIT_MODE",
    "LLAMA_ARG_TENSOR_SPLIT",
    "LLAMA_ARG_MAIN_GPU",
    "LLAMA_ARG_OVERRIDE_TENSOR",
    "LLAMA_ARG_N_GPU_LAYERS_DRAFT",
    "LLAMA_ARG_FIT",
    "LLAMA_ARG_FIT_TARGET",
    "LLAMA_ARG_FIT_CTX",
    "LLAMA_ARG_KV_OFFLOAD",
    "LLAMA_ARG_MMPROJ_OFFLOAD",
    "MTMD_BACKEND_DEVICE",
];

const CPU_IGNORED_VALUE_FLAGS: &[&str] = &[
    "-dev",
    "--device",
    "-ngl",
    "--gpu-layers",
    "--n-gpu-layers",
    "-mg",
    "--main-gpu",
    "-ts",
    "--tensor-split",
    "-sm",
    "--split-mode",
    "-devd",
    "--device-draft",
    "--spec-draft-device",
    "-ngld",
    "--gpu-layers-draft",
    "--n-gpu-layers-draft",
    "--spec-draft-ngl",
    "-mmdev",
    "--mmproj-device",
    "-ot",
    "--override-tensor",
    "-otd",
    "--override-tensor-draft",
    "--spec-draft-override-tensor",
    "--rpc",
    "--fit",
    "-fit",
    "--fit-target",
    "-fitt",
    "--fit-ctx",
    "-fitc",
];
const CPU_IGNORED_SWITCHES: &[&str] = &["-kvo", "--kv-offload", "--mmproj-offload", "--op-offload"];

/// Compute resource used by llama.cpp for model inference.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum ComputeDevice {
    /// Let llama.cpp discover and use its default accelerator(s).
    #[default]
    Auto,
    /// Keep the model on the CPU by disabling GPU layer offload.
    Cpu,
    /// Restrict offloading to the given llama.cpp backend device list.
    Devices(String),
}

/// Number of layers offloaded to the GPU, or engine-managed placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuLayers {
    /// Let the engine choose placement (`--gpu-layers auto`).
    Auto,
    /// Offload a fixed number of layers (`-ngl N`).
    Count(u32),
}

impl Default for GpuLayers {
    fn default() -> Self {
        Self::Count(999)
    }
}

impl GpuLayers {
    /// Fixed layer count, or `None` when placement is engine-managed.
    pub fn count(self) -> Option<u32> {
        match self {
            Self::Auto => None,
            Self::Count(count) => Some(count),
        }
    }
}

impl fmt::Display for GpuLayers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Count(count) => write!(f, "{count}"),
        }
    }
}

impl FromStr for GpuLayers {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        value
            .parse()
            .map(Self::Count)
            .map_err(|_| format!("gpu layers must be a number or 'auto', got '{value}'"))
    }
}

impl<'de> serde::Deserialize<'de> for GpuLayers {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum Repr {
            Count(u32),
            Mode(String),
        }

        match Repr::deserialize(deserializer)? {
            Repr::Count(count) => Ok(Self::Count(count)),
            Repr::Mode(mode) if mode.eq_ignore_ascii_case("auto") => Ok(Self::Auto),
            Repr::Mode(mode) => Err(serde::de::Error::custom(format!(
                "gpu_layers must be a number or 'auto', got '{mode}'"
            ))),
        }
    }
}

/// LoRA adapter attached at launch.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapter {
    /// Resolved adapter file.
    pub path: PathBuf,
    /// Optional scale passed as `PATH:SCALE` to `--lora-scaled`.
    pub scale: Option<f32>,
}

/// Speculative decoding / multi-token prediction settings.
#[derive(Debug, Default, Clone)]
pub struct SpeculativeArgs {
    pub spec_type: Option<String>,
    pub model: Option<PathBuf>,
    pub draft_max: Option<u32>,
    pub draft_p_min: Option<f32>,
    pub draft_cache_type_k: Option<String>,
    pub draft_cache_type_v: Option<String>,
}

/// Multimodal projector settings.
#[derive(Debug, Default, Clone)]
pub struct VisionArgs {
    pub projector: Option<PathBuf>,
    /// `false` emits `--no-mmproj-offload`; `None` leaves the engine default.
    pub offload: Option<bool>,
}

/// Engine tuning flags shared by `llama-cli` and `llama-server`.
///
/// These are typed replacements for the long `extra_args` blocks that were
/// repeated in every model profile. Anything not represented here still goes
/// through `extra_args`.
#[derive(Debug, Default, Clone)]
pub struct EngineArgs {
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
    pub speculative: SpeculativeArgs,
    pub vision: VisionArgs,
    pub lora: Vec<LoraAdapter>,
}

impl EngineArgs {
    /// Append the typed engine flags in a stable order.
    ///
    /// Values supplied through `extra_args` are appended by [`Config::build_common_flags`].
    pub fn push_flags(&self, flags: &mut Vec<String>) {
        self.push_flags_for_device(flags, false);
    }

    fn push_flags_for_device(&self, flags: &mut Vec<String>, cpu_only: bool) {
        push_opt(flags, "--load-mode", self.load_mode.as_deref());
        if !cpu_only {
            push_opt(flags, "--split-mode", self.split_mode.as_deref());
        }
        push_opt(flags, "--ubatch-size", self.ubatch_size);
        push_opt(flags, "--threads-batch", self.batch_threads);
        push_opt(flags, "--cache-type-k", self.cache_type_k.as_deref());
        push_opt(flags, "--cache-type-v", self.cache_type_v.as_deref());
        push_opt(flags, "--parallel", self.parallel);
        push_opt(flags, "--reasoning", self.reasoning.as_deref());
        match self.jinja {
            Some(true) => flags.push("--jinja".to_string()),
            Some(false) => flags.push("--no-jinja".to_string()),
            None => {}
        }
        if !cpu_only {
            if let Some(fit) = self.fit {
                flags.push("--fit".to_string());
                flags.push(if fit { "on" } else { "off" }.to_string());
            }
            push_opt(flags, "--fit-target", self.fit_target);
        }
        push_opt(flags, "--cache-ram", self.cache_ram);
        push_opt(flags, "--n-cpu-moe", self.n_cpu_moe);

        if let Some(ref spec_type) = self.speculative.spec_type {
            flags.push("--spec-type".to_string());
            flags.push(spec_type.clone());
        }
        if let Some(ref model) = self.speculative.model {
            flags.push("--model-draft".to_string());
            flags.push(model.to_string_lossy().to_string());
        }
        push_opt(flags, "--spec-draft-n-max", self.speculative.draft_max);
        if let Some(p_min) = self.speculative.draft_p_min {
            flags.push("--spec-draft-p-min".to_string());
            flags.push(p_min.to_string());
        }
        push_opt(
            flags,
            "--spec-draft-type-k",
            self.speculative.draft_cache_type_k.as_deref(),
        );
        push_opt(
            flags,
            "--spec-draft-type-v",
            self.speculative.draft_cache_type_v.as_deref(),
        );

        if let Some(ref projector) = self.vision.projector {
            flags.push("--mmproj".to_string());
            flags.push(projector.to_string_lossy().to_string());
        }
        if self.vision.offload == Some(false) {
            flags.push("--no-mmproj-offload".to_string());
        }

        for adapter in &self.lora {
            let path = adapter.path.to_string_lossy();
            if let Some(scale) = adapter.scale {
                flags.push("--lora-scaled".to_string());
                flags.push(format!("{path}:{scale}"));
            } else {
                flags.push("--lora".to_string());
                flags.push(path.into_owned());
            }
        }
    }
}

fn push_opt<T: fmt::Display>(flags: &mut Vec<String>, flag: &str, value: Option<T>) {
    if let Some(value) = value {
        flags.push(flag.to_string());
        flags.push(value.to_string());
    }
}

impl ComputeDevice {
    /// Human-readable value used in startup output.
    pub fn display_name(&self) -> &str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "CPU",
            Self::Devices(devices) => devices,
        }
    }
}

impl fmt::Display for ComputeDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

impl FromStr for ComputeDevice {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        if value.is_empty() {
            return Err("device cannot be empty".to_string());
        }

        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if value.eq_ignore_ascii_case("cpu") {
            return Ok(Self::Cpu);
        }

        let devices = value
            .split(',')
            .map(str::trim)
            .map(|device| {
                let lower = device.to_ascii_lowercase();
                if let Some(index) = lower.strip_prefix("gpu")
                    && !index.is_empty()
                    && index.chars().all(|c| c.is_ascii_digit())
                {
                    return Ok(format!("CUDA{index}"));
                }
                if device.is_empty() {
                    Err("device list contains an empty entry".to_string())
                } else {
                    Ok(device.to_string())
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self::Devices(devices.join(",")))
    }
}

/// Immutable application configuration, loaded from environment variables.
#[derive(Clone)]
pub struct Config {
    // Paths
    pub bin_dir: Option<PathBuf>,
    pub models_dir: PathBuf,

    // GPU / Hardware
    pub device: ComputeDevice,
    pub gpu_layers: GpuLayers,
    pub tensor_split: Option<String>,
    pub main_gpu: Option<u32>,
    pub flash_attn: bool,
    pub mlock: bool,

    // Inference
    pub ctx_size: u32,
    pub batch_size: u32,
    pub threads: u32,

    // Server
    pub host: String,
    pub port: u16,

    // REPL / Prompt
    pub system_prompt: String,
    pub chat_template: Option<ChatTemplate>,

    // Sampling defaults (None = use llama.cpp default)
    pub temperature: Option<f32>,
    pub max_tokens: Option<i32>,
    pub ctx_overflow: String,
    pub stop: Vec<String>,
    pub top_k: Option<i32>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,

    // Download
    pub download_connections: u8,
    pub hf_token: Option<String>,

    // Logging
    pub log_level: String,

    // Typed engine tuning (cache types, batching, speculation, vision, LoRA)
    pub engine: EngineArgs,

    // Advanced llama.cpp / ik_llama.cpp arguments
    pub extra_args: Vec<String>,

    // Child-process environment variables applied to llama-server / llama-cli
    pub env: BTreeMap<String, String>,
}

impl Config {
    /// Load configuration from environment variables with sensible defaults.
    pub fn from_env() -> Self {
        #[allow(clippy::cast_possible_truncation)]
        let default_threads = std::thread::available_parallelism().map_or(8, |n| n.get() as u32);

        let default_models_dir = dirs::data_dir().map_or_else(
            || {
                dirs::home_dir()
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join(".local/share/llama/models")
            },
            |d| d.join("llama").join("models"),
        );

        Self {
            bin_dir: env_opt("LLAMA_BIN_DIR").map(PathBuf::from),
            models_dir: PathBuf::from(
                env_or("LLAMA_MODELS_DIR", &default_models_dir.to_string_lossy()).as_ref(),
            ),
            device: env_parse("LLAMA_DEVICE", ComputeDevice::Auto),
            gpu_layers: env_parse("LLAMA_GPU_LAYERS", GpuLayers::default()),
            tensor_split: env_opt("LLAMA_TENSOR_SPLIT"),
            main_gpu: env_opt("LLAMA_MAIN_GPU").and_then(|v| v.parse().ok()),
            flash_attn: env_bool("LLAMA_FLASH_ATTN", true),
            mlock: env_bool("LLAMA_MLOCK", true),
            ctx_size: env_parse("LLAMA_CTX_SIZE", 32768),
            batch_size: env_parse("LLAMA_BATCH_SIZE", 2048),
            threads: env_parse("LLAMA_THREADS", default_threads),
            host: env_or("LLAMA_HOST", "127.0.0.1").to_string(),
            port: env_parse("LLAMA_PORT", 8080),
            system_prompt: {
                let from_file =
                    env_opt("LLAMA_SYSTEM_PROMPT_FILE").and_then(|path| read_file_or_warn(&path));
                from_file.unwrap_or_else(|| {
                    env_or("LLAMA_SYSTEM_PROMPT", "You are a helpful assistant.").to_string()
                })
            },
            chat_template: {
                let file_path = env_opt("LLAMA_PROMPT_TEMPLATE_FILE");
                let string_val = env_opt("LLAMA_PROMPT_TEMPLATE");
                if let Some(path) = file_path {
                    let p = PathBuf::from(&path);
                    if p.is_file() {
                        Some(ChatTemplate::File(p))
                    } else {
                        tracing::warn!("Chat template file not found: {path}");
                        string_val.map(ChatTemplate::Value)
                    }
                } else {
                    string_val.map(ChatTemplate::Value)
                }
            },
            temperature: env_opt("LLAMA_TEMPERATURE").and_then(|v| v.parse().ok()),
            max_tokens: env_opt("LLAMA_MAX_TOKENS").and_then(|v| v.parse().ok()),
            ctx_overflow: env_or("LLAMA_CTX_OVERFLOW", "shift").to_string(),
            stop: env_opt("LLAMA_STOP").map_or_default(|s| {
                s.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            }),
            top_k: env_opt("LLAMA_TOP_K").and_then(|v| v.parse().ok()),
            repeat_penalty: env_opt("LLAMA_REPEAT_PENALTY").and_then(|v| v.parse().ok()),
            presence_penalty: env_opt("LLAMA_PRESENCE_PENALTY").and_then(|v| v.parse().ok()),
            top_p: env_opt("LLAMA_TOP_P").and_then(|v| v.parse().ok()),
            min_p: env_opt("LLAMA_MIN_P").and_then(|v| v.parse().ok()),
            download_connections: env_parse("LLAMA_DOWNLOAD_CONNECTIONS", 4),
            hf_token: env_opt("HF_TOKEN"),
            log_level: env_or("LLAMA_LOG", "info").to_string(),
            engine: EngineArgs::default(),
            extra_args: Vec::new(),
            env: BTreeMap::new(),
        }
    }

    /// Resolve a llama.cpp binary by name.
    ///
    /// Checks `bin_dir` first, then falls back to PATH search.
    pub fn find_binary(&self, name: &str) -> Result<PathBuf, LlamaError> {
        if let Some(ref dir) = self.bin_dir {
            let path = dir.join(name);
            if path.is_file() {
                return Ok(path);
            }
            return Err(LlamaError::BinaryNotFound {
                name: format!("{} (not found in {})", name, dir.display()),
            });
        }

        which::which(name).map_err(|_| LlamaError::BinaryNotFound {
            name: name.to_string(),
        })
    }

    /// Build common CLI flags for llama-server / llama-cli, mirroring the
    /// shell script's `build_common_flags()`.
    pub fn build_common_flags(&self, model_path: &Path) -> Vec<String> {
        let mut flags = vec![
            "-m".to_string(),
            model_path.to_string_lossy().to_string(),
            "-c".to_string(),
            self.ctx_size.to_string(),
            "-b".to_string(),
            self.batch_size.to_string(),
            "-t".to_string(),
            self.threads.to_string(),
        ];

        match self.effective_gpu_layers() {
            GpuLayers::Auto => {
                flags.push("--gpu-layers".to_string());
                flags.push("auto".to_string());
            }
            GpuLayers::Count(count) => {
                flags.push("-ngl".to_string());
                flags.push(count.to_string());
            }
        }

        if !matches!(self.device, ComputeDevice::Cpu) {
            if let ComputeDevice::Devices(ref devices) = self.device {
                flags.push("--device".to_string());
                flags.push(devices.clone());
            }

            if let Some(main_gpu) = self.main_gpu {
                flags.push("--main-gpu".to_string());
                flags.push(main_gpu.to_string());
            }

            if let Some(ref ts) = self.tensor_split {
                flags.push("--tensor-split".to_string());
                flags.push(ts.clone());
            }
        }

        flags.push("-fa".to_string());
        flags.push(if self.flash_attn { "on" } else { "off" }.to_string());

        if self.mlock {
            flags.push("--mlock".to_string());
        }

        self.engine
            .push_flags_for_device(&mut flags, self.is_cpu_only());

        // Sampling defaults
        if let Some(temp) = self.temperature {
            flags.push("--temp".to_string());
            flags.push(temp.to_string());
        }
        if let Some(max) = self.max_tokens {
            flags.push("-n".to_string());
            flags.push(max.to_string());
        }
        if self.ctx_overflow == "stop" {
            flags.push("--no-context-shift".to_string());
        }
        if let Some(k) = self.top_k {
            flags.push("--top-k".to_string());
            flags.push(k.to_string());
        }
        if let Some(rp) = self.repeat_penalty {
            flags.push("--repeat-penalty".to_string());
            flags.push(rp.to_string());
        }
        if let Some(pp) = self.presence_penalty {
            flags.push("--presence-penalty".to_string());
            flags.push(pp.to_string());
        }
        if let Some(p) = self.top_p {
            flags.push("--top-p".to_string());
            flags.push(p.to_string());
        }
        if let Some(mp) = self.min_p {
            flags.push("--min-p".to_string());
            flags.push(mp.to_string());
        }

        // Chat template
        match &self.chat_template {
            Some(ChatTemplate::File(path)) => {
                flags.push("--chat-template-file".to_string());
                flags.push(path.to_string_lossy().to_string());
            }
            Some(ChatTemplate::Value(val)) => {
                flags.push("--chat-template".to_string());
                flags.push(val.clone());
            }
            None => {}
        }

        if self.is_cpu_only() {
            self.push_cpu_args(&mut flags);
        } else {
            flags.extend(self.extra_args.iter().cloned());
        }

        flags
    }

    fn push_cpu_args(&self, flags: &mut Vec<String>) {
        let mut extra = self.extra_args.iter();
        while let Some(arg) = extra.next() {
            let inline = arg.split_once('=');
            let name = inline.map_or(arg.as_str(), |(name, _)| name);
            if CPU_IGNORED_VALUE_FLAGS.contains(&name) {
                if inline.is_none() {
                    extra.next();
                }
            } else if !CPU_IGNORED_SWITCHES.contains(&name) {
                flags.push(arg.clone());
            }
        }
        flags.extend(
            [
                "--device",
                "none",
                "--device-draft",
                "none",
                "-ngld",
                "0",
                "--no-kv-offload",
                "--no-mmproj-offload",
            ]
            .map(str::to_owned),
        );
    }

    /// GPU layers after applying the selected compute resource.
    pub fn effective_gpu_layers(&self) -> GpuLayers {
        if matches!(self.device, ComputeDevice::Cpu) {
            GpuLayers::Count(0)
        } else {
            self.gpu_layers
        }
    }

    /// Whether inference has explicitly been restricted to the CPU.
    pub fn is_cpu_only(&self) -> bool {
        matches!(self.device, ComputeDevice::Cpu)
    }
}

/// Attempt to read a file at `path`. Returns trimmed contents on success,
/// logs a warning and returns `None` on failure.
fn read_file_or_warn(path: &str) -> Option<String> {
    match std::fs::read_to_string(path) {
        Ok(contents) => Some(contents.trim().to_string()),
        Err(e) => {
            tracing::warn!("Could not read file {path}: {e}");
            None
        }
    }
}

/// Read an env var, returning `None` if unset or empty.
fn env_opt(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

/// Read an env var with a default fallback.
fn env_or<'a>(key: &str, default: &'a str) -> std::borrow::Cow<'a, str> {
    match env_opt(key) {
        Some(v) => std::borrow::Cow::Owned(v),
        None => std::borrow::Cow::Borrowed(default),
    }
}

/// Read an env var and parse it, falling back to a default on missing or bad parse.
fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T {
    env_opt(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Read an env var as a boolean (`"1"` / `"true"` = true, `"0"` / `"false"` = false).
fn env_bool(key: &str, default: bool) -> bool {
    match env_opt(key).as_deref() {
        Some("1" | "true" | "yes") => true,
        Some("0" | "false" | "no") => false,
        _ => default,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::path::Path;

    /// All env var keys that Config reads from.
    const ALL_CONFIG_KEYS: &[&str] = &[
        "LLAMA_BIN_DIR",
        "LLAMA_MODELS_DIR",
        "LLAMA_DEVICE",
        "LLAMA_GPU_LAYERS",
        "LLAMA_TENSOR_SPLIT",
        "LLAMA_MAIN_GPU",
        "LLAMA_FLASH_ATTN",
        "LLAMA_MLOCK",
        "LLAMA_CTX_SIZE",
        "LLAMA_BATCH_SIZE",
        "LLAMA_THREADS",
        "LLAMA_HOST",
        "LLAMA_PORT",
        "LLAMA_SYSTEM_PROMPT",
        "LLAMA_SYSTEM_PROMPT_FILE",
        "LLAMA_PROMPT_TEMPLATE_FILE",
        "LLAMA_PROMPT_TEMPLATE",
        "LLAMA_TEMPERATURE",
        "LLAMA_MAX_TOKENS",
        "LLAMA_CTX_OVERFLOW",
        "LLAMA_STOP",
        "LLAMA_TOP_K",
        "LLAMA_REPEAT_PENALTY",
        "LLAMA_PRESENCE_PENALTY",
        "LLAMA_TOP_P",
        "LLAMA_MIN_P",
        "LLAMA_DOWNLOAD_CONNECTIONS",
        "LLAMA_LOG",
    ];

    fn clear_env() {
        for key in ALL_CONFIG_KEYS {
            unsafe { std::env::remove_var(key) };
        }
    }

    #[test]
    fn test_defaults_are_sensible() {
        let _env = crate::test_support::lock_env();
        clear_env();

        let config = Config::from_env();
        assert_eq!(config.device, ComputeDevice::Auto);
        assert_eq!(config.gpu_layers, GpuLayers::Count(999));
        assert_eq!(config.main_gpu, None);
        assert!(config.flash_attn);
        assert!(config.mlock);
        assert_eq!(config.ctx_size, 32768);
        assert_eq!(config.batch_size, 2048);
        assert!(config.threads > 0);
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 8080);
        assert_eq!(config.system_prompt, "You are a helpful assistant.");
        assert_eq!(config.download_connections, 4);
        assert_eq!(config.log_level, "info");
        assert!(config.bin_dir.is_none());
        assert!(config.tensor_split.is_none());
        assert!(config.hf_token.is_none());

        // New defaults
        assert!(config.chat_template.is_none());
        assert!(config.temperature.is_none());
        assert!(config.max_tokens.is_none());
        assert_eq!(config.ctx_overflow, "shift");
        assert_eq!(config.stop, [] as [std::string::String; 0]);
        assert!(config.top_k.is_none());
        assert!(config.repeat_penalty.is_none());
        assert!(config.presence_penalty.is_none());
        assert!(config.top_p.is_none());
        assert!(config.min_p.is_none());
    }

    #[test]
    fn test_env_bool_parsing() {
        let _env = crate::test_support::lock_env();
        assert!(env_bool("_TEST_NONEXISTENT_BOOL", true));
        assert!(!env_bool("_TEST_NONEXISTENT_BOOL", false));

        unsafe { std::env::set_var("_TEST_BOOL", "0") };
        assert!(!env_bool("_TEST_BOOL", true));

        unsafe { std::env::set_var("_TEST_BOOL", "1") };
        assert!(env_bool("_TEST_BOOL", false));

        unsafe { std::env::set_var("_TEST_BOOL", "false") };
        assert!(!env_bool("_TEST_BOOL", true));

        unsafe { std::env::set_var("_TEST_BOOL", "true") };
        assert!(env_bool("_TEST_BOOL", false));

        unsafe { std::env::remove_var("_TEST_BOOL") };
    }

    #[test]
    fn test_env_parse() {
        let _env = crate::test_support::lock_env();
        unsafe { std::env::set_var("_TEST_U32", "42") };
        assert_eq!(env_parse::<u32>("_TEST_U32", 0), 42);

        unsafe { std::env::set_var("_TEST_U32", "not_a_number") };
        assert_eq!(env_parse::<u32>("_TEST_U32", 99), 99);

        unsafe { std::env::remove_var("_TEST_U32") };
        assert_eq!(env_parse::<u32>("_TEST_U32", 99), 99);
    }

    #[test]
    fn test_common_flags_basic() {
        let _env = crate::test_support::lock_env();
        unsafe { std::env::remove_var("LLAMA_TENSOR_SPLIT") };
        let mut config = Config::from_env();
        config.device = ComputeDevice::Auto;
        config.gpu_layers = GpuLayers::Count(999);
        config.main_gpu = None;
        config.ctx_size = 32768;
        config.batch_size = 2048;
        config.threads = 8;
        config.tensor_split = None;
        config.flash_attn = true;
        config.mlock = true;

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));

        assert!(flags.contains(&"-m".to_string()));
        assert!(flags.contains(&"/models/test.gguf".to_string()));
        assert!(flags.contains(&"-ngl".to_string()));
        assert!(flags.contains(&"999".to_string()));
        assert!(flags.contains(&"--mlock".to_string()));
        let fa_idx = flags.iter().position(|f| f == "-fa").expect("has -fa");
        assert_eq!(flags[fa_idx + 1], "on");
        // no tensor-split when None
        assert!(!flags.contains(&"--tensor-split".to_string()));
    }

    #[test]
    fn test_common_flags_auto_gpu_layers() {
        let _env = crate::test_support::lock_env();
        let mut config = Config::from_env();
        config.gpu_layers = GpuLayers::Auto;

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        let idx = flags
            .iter()
            .position(|f| f == "--gpu-layers")
            .expect("has --gpu-layers");
        assert_eq!(flags[idx + 1], "auto");
        assert!(!flags.contains(&"-ngl".to_string()));
    }

    #[test]
    fn test_common_flags_with_tensor_split() {
        let _env = crate::test_support::lock_env();
        let mut config = Config::from_env();
        config.tensor_split = Some("14,12".to_string());

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        let ts_idx = flags.iter().position(|f| f == "--tensor-split");
        assert!(ts_idx.is_some());
        assert_eq!(flags[ts_idx.expect("just checked") + 1], "14,12");
    }

    #[test]
    fn test_compute_device_parsing() {
        let _env = crate::test_support::lock_env();
        assert_eq!("auto".parse(), Ok(ComputeDevice::Auto));
        assert_eq!("CPU".parse(), Ok(ComputeDevice::Cpu));
        assert_eq!(
            "gpu1".parse(),
            Ok(ComputeDevice::Devices("CUDA1".to_string()))
        );
        assert_eq!(
            "gpu0,gpu2".parse(),
            Ok(ComputeDevice::Devices("CUDA0,CUDA2".to_string()))
        );
        assert_eq!(
            "Vulkan0".parse(),
            Ok(ComputeDevice::Devices("Vulkan0".to_string()))
        );
        assert!("".parse::<ComputeDevice>().is_err());
        assert!("gpu0,,gpu1".parse::<ComputeDevice>().is_err());
    }

    #[test]
    fn test_gpu_layers_parsing() {
        let _env = crate::test_support::lock_env();
        assert_eq!("auto".parse(), Ok(GpuLayers::Auto));
        assert_eq!("AUTO".parse(), Ok(GpuLayers::Auto));
        assert_eq!("999".parse(), Ok(GpuLayers::Count(999)));
        assert!("many".parse::<GpuLayers>().is_err());

        let auto: GpuLayers = serde_yaml_ng::from_str("auto").expect("parse auto");
        assert_eq!(auto, GpuLayers::Auto);
        let count: GpuLayers = serde_yaml_ng::from_str("80").expect("parse count");
        assert_eq!(count, GpuLayers::Count(80));
        assert!(serde_yaml_ng::from_str::<GpuLayers>("sometimes").is_err());
    }

    #[test]
    fn test_engine_flags_are_typed() {
        let _env = crate::test_support::lock_env();
        let mut config = Config::from_env();
        config.engine.load_mode = Some("mmap+mlock".to_string());
        config.engine.split_mode = Some("layer".to_string());
        config.engine.ubatch_size = Some(512);
        config.engine.batch_threads = Some(16);
        config.engine.cache_type_k = Some("q4_0".to_string());
        config.engine.cache_type_v = Some("q4_0".to_string());
        config.engine.parallel = Some(1);
        config.engine.reasoning = Some("off".to_string());
        config.engine.jinja = Some(true);
        config.engine.fit = Some(true);
        config.engine.fit_target = Some(768);
        config.engine.cache_ram = Some(2048);
        config.engine.n_cpu_moe = Some(28);
        config.engine.speculative.spec_type = Some("draft-mtp".to_string());
        config.engine.speculative.draft_max = Some(1);
        config.engine.speculative.draft_p_min = Some(0.0);
        config.engine.speculative.draft_cache_type_k = Some("q4_0".to_string());
        config.engine.speculative.draft_cache_type_v = Some("q4_0".to_string());
        config.engine.vision.projector = Some(PathBuf::from("/models/mmproj.gguf"));
        config.engine.vision.offload = Some(false);
        config.engine.lora = vec![LoraAdapter {
            path: PathBuf::from("/models/adapter.gguf"),
            scale: Some(0.5),
        }];

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));

        let check = |flag: &str| {
            let idx = flags
                .iter()
                .position(|f| f == flag)
                .unwrap_or_else(|| panic!("missing {flag} in {flags:?}"));
            flags[idx + 1].clone()
        };
        assert_eq!(check("--load-mode"), "mmap+mlock");
        assert_eq!(check("--split-mode"), "layer");
        assert_eq!(check("--ubatch-size"), "512");
        assert_eq!(check("--threads-batch"), "16");
        assert_eq!(check("--cache-type-k"), "q4_0");
        assert_eq!(check("--cache-type-v"), "q4_0");
        assert_eq!(check("--parallel"), "1");
        assert_eq!(check("--reasoning"), "off");
        assert!(flags.contains(&"--jinja".to_string()));
        assert_eq!(check("--fit"), "on");
        assert_eq!(check("--fit-target"), "768");
        assert_eq!(check("--cache-ram"), "2048");
        assert_eq!(check("--n-cpu-moe"), "28");
        assert_eq!(check("--spec-type"), "draft-mtp");
        assert_eq!(check("--spec-draft-n-max"), "1");
        assert_eq!(check("--spec-draft-p-min"), "0");
        assert_eq!(check("--spec-draft-type-k"), "q4_0");
        assert_eq!(check("--spec-draft-type-v"), "q4_0");
        assert_eq!(check("--mmproj"), "/models/mmproj.gguf");
        assert!(flags.contains(&"--no-mmproj-offload".to_string()));
        assert_eq!(check("--lora-scaled"), "/models/adapter.gguf:0.5");
    }

    #[test]
    fn test_engine_jinja_can_be_disabled() {
        let _env = crate::test_support::lock_env();
        let mut config = Config::from_env();
        config.engine.jinja = Some(false);
        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        assert!(flags.contains(&"--no-jinja".to_string()));
        assert!(!flags.contains(&"--jinja".to_string()));
    }

    #[test]
    fn test_common_flags_with_explicit_gpu() {
        let _env = crate::test_support::lock_env();
        let mut config = Config::from_env();
        config.device = ComputeDevice::Devices("CUDA1".to_string());
        config.main_gpu = None;

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        let device_idx = flags
            .iter()
            .position(|f| f == "--device")
            .expect("has --device");
        assert_eq!(flags[device_idx + 1], "CUDA1");
        assert!(!flags.contains(&"--main-gpu".to_string()));
    }

    #[test]
    fn test_common_flags_cpu_disables_gpu_placement() {
        let _env = crate::test_support::lock_env();
        let mut config = Config::from_env();
        config.device = ComputeDevice::Cpu;
        config.gpu_layers = GpuLayers::Count(999);
        config.main_gpu = Some(1);
        config.tensor_split = Some("1,1".to_string());
        config.extra_args = [
            "--device",
            "CUDA1",
            "--gpu-layers=99",
            "--device-draft",
            "CUDA1",
            "--gpu-layers-draft",
            "99",
            "--override-tensor",
            "foo=CUDA1",
            "--mmproj-device",
            "CUDA1",
            "--mmproj-offload",
            "--kv-offload",
            "--temp",
            "0.1",
        ]
        .map(str::to_string)
        .to_vec();

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        let ngl_idx = flags.iter().position(|f| f == "-ngl").expect("has -ngl");
        assert_eq!(flags[ngl_idx + 1], "0");
        let has_pair = |flag: &str, value: &str| flags.windows(2).any(|pair| pair == [flag, value]);
        assert!(has_pair("--device", "none"));
        assert!(has_pair("--device-draft", "none"));
        assert!(has_pair("-ngld", "0"));
        assert!(has_pair("--temp", "0.1"));
        for excluded in [
            "CUDA1",
            "--gpu-layers=99",
            "--main-gpu",
            "--tensor-split",
            "--override-tensor",
            "--mmproj-device",
            "--mmproj-offload",
            "--kv-offload",
        ] {
            assert!(!flags.iter().any(|arg| arg == excluded), "{excluded}");
        }
    }

    #[test]
    fn test_common_flags_with_explicit_main_gpu() {
        let _env = crate::test_support::lock_env();
        let mut config = Config::from_env();
        config.device = ComputeDevice::Auto;
        config.main_gpu = Some(1);

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        let main_gpu_idx = flags
            .iter()
            .position(|f| f == "--main-gpu")
            .expect("has --main-gpu");
        assert_eq!(flags[main_gpu_idx + 1], "1");
    }

    #[test]
    fn test_common_flags_flash_attn_off() {
        let _env = crate::test_support::lock_env();
        let mut config = Config::from_env();
        config.flash_attn = false;

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        let fa_idx = flags.iter().position(|f| f == "-fa");
        assert!(fa_idx.is_some());
        assert_eq!(flags[fa_idx.expect("just checked") + 1], "off");
    }

    #[test]
    fn test_common_flags_mlock_off() {
        let _env = crate::test_support::lock_env();
        let mut config = Config::from_env();
        config.mlock = false;

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        assert!(!flags.contains(&"--mlock".to_string()));
    }

    #[test]
    fn test_find_binary_with_explicit_dir() {
        let _env = crate::test_support::lock_env();
        let config = Config {
            bin_dir: Some(PathBuf::from("/nonexistent/bin")),
            ..Config::from_env()
        };
        let result = config.find_binary("llama-server");
        assert!(result.is_err());
    }

    // ─── System prompt from file tests ──────────────────────────────────────
    // Combined into one test to avoid env var race conditions across parallel tests.

    #[test]
    fn test_system_prompt_file_loading() {
        let _env = crate::test_support::lock_env();
        clear_env();

        // 1. File exists → use file content (trimmed)
        let tmp = tempfile::NamedTempFile::new().expect("create temp file");
        std::fs::write(tmp.path(), "You are a pirate.\n").expect("write");
        unsafe { std::env::set_var("LLAMA_SYSTEM_PROMPT_FILE", tmp.path().to_str().unwrap()) };
        let config = Config::from_env();
        assert_eq!(config.system_prompt, "You are a pirate.");

        // 2. File exists AND LLAMA_SYSTEM_PROMPT set → file wins
        unsafe { std::env::set_var("LLAMA_SYSTEM_PROMPT", "From env") };
        let config = Config::from_env();
        assert_eq!(config.system_prompt, "You are a pirate.");

        // 3. File missing → falls back to LLAMA_SYSTEM_PROMPT
        unsafe { std::env::set_var("LLAMA_SYSTEM_PROMPT_FILE", "/nonexistent/prompt.txt") };
        unsafe { std::env::set_var("LLAMA_SYSTEM_PROMPT", "Custom prompt") };
        let config = Config::from_env();
        assert_eq!(config.system_prompt, "Custom prompt");

        // 4. File missing, no LLAMA_SYSTEM_PROMPT → default
        unsafe { std::env::remove_var("LLAMA_SYSTEM_PROMPT") };
        let config = Config::from_env();
        assert_eq!(config.system_prompt, "You are a helpful assistant.");

        unsafe { std::env::remove_var("LLAMA_SYSTEM_PROMPT_FILE") };
    }

    // ─── Prompt template tests ──────────────────────────────────────────────
    // Combined into one test to avoid env var race conditions across parallel tests.

    #[test]
    fn test_prompt_template_loading() {
        let _env = crate::test_support::lock_env();
        clear_env();

        // 1. Neither set → None
        let config = Config::from_env();
        assert!(config.chat_template.is_none());

        // 2. String only → ChatTemplate::Value
        unsafe { std::env::set_var("LLAMA_PROMPT_TEMPLATE", "llama3") };
        let config = Config::from_env();
        assert!(matches!(config.chat_template, Some(ChatTemplate::Value(ref v)) if v == "llama3"));

        // 3. File exists → ChatTemplate::File
        let tmp = tempfile::NamedTempFile::new().expect("create temp file");
        std::fs::write(tmp.path(), "{% for m in messages %}...{% endfor %}").expect("write");
        unsafe { std::env::set_var("LLAMA_PROMPT_TEMPLATE_FILE", tmp.path().to_str().unwrap()) };
        let config = Config::from_env();
        assert!(matches!(config.chat_template, Some(ChatTemplate::File(_))));

        // 4. File missing → falls back to string value
        unsafe { std::env::set_var("LLAMA_PROMPT_TEMPLATE_FILE", "/nonexistent/template.jinja") };
        unsafe { std::env::set_var("LLAMA_PROMPT_TEMPLATE", "chatml") };
        let config = Config::from_env();
        assert!(matches!(config.chat_template, Some(ChatTemplate::Value(ref v)) if v == "chatml"));

        unsafe { std::env::remove_var("LLAMA_PROMPT_TEMPLATE_FILE") };
        unsafe { std::env::remove_var("LLAMA_PROMPT_TEMPLATE") };
    }

    // ─── Sampling flags tests ───────────────────────────────────────────────

    #[test]
    fn test_common_flags_with_sampling_params() {
        let _env = crate::test_support::lock_env();
        clear_env();
        let mut config = Config::from_env();
        config.temperature = Some(0.7);
        config.max_tokens = Some(2048);
        config.top_k = Some(40);
        config.repeat_penalty = Some(1.1);
        config.presence_penalty = Some(0.5);
        config.top_p = Some(0.9);
        config.min_p = Some(0.05);

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));

        let check_flag = |name: &str, expected: &str| {
            let idx = flags.iter().position(|f| f == name).unwrap_or_else(|| {
                panic!("expected flag {name} in flags: {flags:?}");
            });
            assert_eq!(flags[idx + 1], expected, "flag {name}");
        };

        check_flag("--temp", "0.7");
        check_flag("-n", "2048");
        check_flag("--top-k", "40");
        check_flag("--repeat-penalty", "1.1");
        check_flag("--presence-penalty", "0.5");
        check_flag("--top-p", "0.9");
        check_flag("--min-p", "0.05");
    }

    #[test]
    fn test_common_flags_no_sampling_when_none() {
        let _env = crate::test_support::lock_env();
        clear_env();
        let config = Config::from_env();
        let flags = config.build_common_flags(Path::new("/models/test.gguf"));

        assert!(!flags.contains(&"--temp".to_string()));
        assert!(!flags.contains(&"-n".to_string()));
        assert!(!flags.contains(&"--top-k".to_string()));
        assert!(!flags.contains(&"--repeat-penalty".to_string()));
        assert!(!flags.contains(&"--presence-penalty".to_string()));
        assert!(!flags.contains(&"--top-p".to_string()));
        assert!(!flags.contains(&"--min-p".to_string()));
        assert!(!flags.contains(&"--no-context-shift".to_string()));
    }

    #[test]
    fn test_common_flags_no_context_shift() {
        let _env = crate::test_support::lock_env();
        clear_env();
        let mut config = Config::from_env();
        config.ctx_overflow = "stop".to_string();

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        assert!(flags.contains(&"--no-context-shift".to_string()));
    }

    #[test]
    fn test_common_flags_chat_template_file() {
        let _env = crate::test_support::lock_env();
        clear_env();
        let mut config = Config::from_env();
        config.chat_template = Some(ChatTemplate::File(PathBuf::from("/tmp/template.jinja")));

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        let idx = flags
            .iter()
            .position(|f| f == "--chat-template-file")
            .expect("has --chat-template-file");
        assert_eq!(flags[idx + 1], "/tmp/template.jinja");
    }

    #[test]
    fn test_common_flags_chat_template_string() {
        let _env = crate::test_support::lock_env();
        clear_env();
        let mut config = Config::from_env();
        config.chat_template = Some(ChatTemplate::Value("chatml".to_string()));

        let flags = config.build_common_flags(Path::new("/models/test.gguf"));
        let idx = flags
            .iter()
            .position(|f| f == "--chat-template")
            .expect("has --chat-template");
        assert_eq!(flags[idx + 1], "chatml");
    }

    // ─── Stop string parsing test ───────────────────────────────────────────

    #[test]
    fn test_stop_string_parsing() {
        let _env = crate::test_support::lock_env();
        clear_env();

        // Unset → empty
        let config = Config::from_env();
        assert_eq!(config.stop, [] as [std::string::String; 0]);

        // Comma-separated with trimming
        unsafe { std::env::set_var("LLAMA_STOP", "<|end|>, ###, STOP") };
        let config = Config::from_env();
        assert_eq!(config.stop, vec!["<|end|>", "###", "STOP"]);

        unsafe { std::env::remove_var("LLAMA_STOP") };
    }
}
