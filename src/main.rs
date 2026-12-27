use clap::{Args, Parser, Subcommand};
use llama_rs::{cli, config, config::ComputeDevice, error::output};
use mimalloc::MiMalloc;
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const ENV_HELP: &str = "\x1b[1mEnvironment variables:\x1b[0m
  LLAMA_MODELS_DIR       Model storage directory       (default: OS data dir)
  LLAMA_BIN_DIR          llama.cpp binary directory    (default: search PATH)
  LLAMA_CONFIG_DIR       Optional base.yaml directory   (default: unset)
  LLAMA_DEVICE           Compute device                (cpu, gpu0, gpu1, CUDA0,...)
  LLAMA_GPU_LAYERS       Layers offloaded to GPU: N or auto (default: 999)
  LLAMA_CTX_SIZE         Context window size           (default: 32768)
  LLAMA_BATCH_SIZE       Batch size                    (default: 2048)
  LLAMA_THREADS          CPU threads                   (default: auto-detect)
  LLAMA_TENSOR_SPLIT     VRAM ratio per GPU            (e.g., 14,12)
  LLAMA_MAIN_GPU         Primary GPU index             (default: llama.cpp choice)
  LLAMA_FLASH_ATTN       Flash attention 1=on 0=off    (default: 1)
  LLAMA_MLOCK            Lock model in RAM             (default: 1)
  LLAMA_HOST             Server bind address           (default: 127.0.0.1)
  LLAMA_PORT             Server port                   (default: 8080)
  LLAMA_SYSTEM_PROMPT    System prompt for REPL        (default: You are a helpful assistant.)
  LLAMA_SYSTEM_PROMPT_FILE  Path to system prompt file (overrides LLAMA_SYSTEM_PROMPT)
  LLAMA_PROMPT_TEMPLATE_FILE  Path to chat template file (overrides LLAMA_PROMPT_TEMPLATE)
  LLAMA_PROMPT_TEMPLATE  Chat template string
  LLAMA_TEMPERATURE      Sampling temperature
  LLAMA_MAX_TOKENS       Max response tokens
  LLAMA_CTX_OVERFLOW     Context overflow: shift|stop  (default: shift)
  LLAMA_STOP             Stop strings, comma-separated (llama run only)
  LLAMA_TOP_K            Top-k sampling
  LLAMA_REPEAT_PENALTY   Repeat penalty
  LLAMA_PRESENCE_PENALTY Presence penalty
  LLAMA_TOP_P            Top-p / nucleus sampling
  LLAMA_MIN_P            Min-p sampling
  LLAMA_DOWNLOAD_CONNECTIONS  Parallel downloads       (default: 4)
  HF_TOKEN               HuggingFace token for gated models
  LLAMA_LOG              Wrapper log level             (default: info)
  LLAMA_LOG_VERBOSITY    llama.cpp engine verbosity    (default: 0)";

#[derive(Parser)]
#[command(
    name = "llama",
    version,
    about = "Ollama-like CLI wrapper for llama.cpp",
    after_help = ENV_HELP,
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args)]
struct BaseArgs {
    /// Base profile layered under the model profile
    #[arg(long, value_name = "FILE")]
    base: Option<PathBuf>,

    /// Disable automatic base.yaml discovery
    #[arg(long)]
    no_base: bool,
}

impl BaseArgs {
    fn layer(&self) -> config::BaseLayer<'_> {
        if self.no_base {
            config::BaseLayer::Disabled
        } else if let Some(path) = self.base.as_deref() {
            config::BaseLayer::Path(path)
        } else {
            config::BaseLayer::Auto
        }
    }
}

#[derive(Args)]
struct ComputeArgs {
    /// Compute resource: cpu, gpu0, gpu1, a backend name, or a comma-separated list
    #[arg(long, value_name = "DEVICE")]
    device: Option<ComputeDevice>,

    /// Load model and inference settings from a YAML profile
    #[arg(short, long, value_name = "FILE")]
    config: Option<PathBuf>,

    #[command(flatten)]
    base: BaseArgs,
}

#[derive(Subcommand)]
enum Commands {
    /// Supervise one on-demand inference worker from a local registry
    Daemon {
        #[arg(short, long)]
        config: PathBuf,
    },
    /// Start interactive REPL with a model
    Run {
        /// Model spec or path (e.g., org/repo:quant, org/file.gguf, /absolute/path.gguf)
        model: Option<String>,
        #[command(flatten)]
        compute: ComputeArgs,
    },
    /// Start API server with a model
    Serve {
        /// Model spec or path (e.g., org/repo:quant, org/file.gguf, /absolute/path.gguf)
        model: Option<String>,
        #[command(flatten)]
        compute: ComputeArgs,
    },
    /// Show the merged configuration for a profile or base.yaml
    Config {
        /// YAML profile to inspect (defaults to base.yaml in the models directory)
        profile: Option<PathBuf>,
        #[command(flatten)]
        base: BaseArgs,
        /// Model path or spec overriding the profile selection
        #[arg(long, value_name = "MODEL")]
        model: Option<String>,
        /// Print the engine argument vector instead of merged YAML
        #[arg(long)]
        args: bool,
    },
    /// Download a GGUF model from HuggingFace
    #[allow(clippy::doc_markdown)]
    Pull {
        /// Model spec (e.g., mradermacher/Qwen3.5-27B-...-GGUF:Q4_K_M)
        #[allow(clippy::doc_markdown)]
        spec: String,
    },
    /// List downloaded models
    Ls,
    /// Delete a downloaded model
    Rm {
        /// Model to delete
        model: String,
    },
}

fn init_logging() {
    let filter = EnvFilter::try_from_env("RUST_LOG")
        .or_else(|_| {
            EnvFilter::try_new(std::env::var("LLAMA_LOG").unwrap_or_else(|_| "info".to_string()))
        })
        .unwrap_or_else(|_| EnvFilter::new("info"));

    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
}

#[tokio::main]
async fn main() {
    init_logging();

    let cli = Cli::parse();
    let mut config = config::Config::from_env();

    let result = match cli.command {
        Commands::Daemon { config } => cli::daemon::exec(&config).await,
        Commands::Run { model, compute } => match prepare_execution(&mut config, model, compute) {
            Ok(model) => cli::run::exec(&config, &model).await,
            Err(error) => Err(error),
        },
        Commands::Serve { model, compute } => {
            match prepare_execution(&mut config, model, compute) {
                Ok(model) => cli::serve::exec(&config, &model).await,
                Err(error) => Err(error),
            }
        }
        Commands::Config {
            profile,
            base,
            model,
            args,
        } => cli::config::exec(cli::config::Options {
            profile: profile.as_deref(),
            base: base.layer(),
            model: model.as_deref(),
            print_args: args,
        }),
        Commands::Pull { spec } => cli::pull::exec(&config, &spec).await,
        Commands::Ls => cli::ls::exec(&config).await,
        Commands::Rm { model } => cli::rm::exec(&config, &model).await,
    };

    if let Err(e) = result {
        output::error(&format!("{e:#}"));
        std::process::exit(1);
    }
}

fn prepare_execution(
    config: &mut config::Config,
    cli_model: Option<String>,
    args: ComputeArgs,
) -> anyhow::Result<String> {
    let base = args.base.layer();

    let profile_model = match args.config {
        Some(path) => apply_profile(config, &path, base)?,
        None => match base {
            config::BaseLayer::Disabled => None,
            config::BaseLayer::Path(path) => {
                apply_profile(config, path, config::BaseLayer::Disabled)?
            }
            config::BaseLayer::Auto => {
                let candidate = config.models_dir.join("base.yaml");
                if candidate.is_file() {
                    apply_profile(config, &candidate, config::BaseLayer::Disabled)?
                } else {
                    None
                }
            }
        },
    };

    if let Some(device) = args.device {
        config.device = device;
    }

    cli_model.or(profile_model).ok_or_else(|| {
        anyhow::anyhow!(
            "missing model: provide <MODEL> or set 'paths.model' in a profile or base.yaml"
        )
    })
}

fn apply_profile(
    config: &mut config::Config,
    path: &std::path::Path,
    base: config::BaseLayer<'_>,
) -> anyhow::Result<Option<String>> {
    config::LoadedProfile::load(path, base)?
        .profile
        .apply(config)
}
