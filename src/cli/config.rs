//! `llama config` — inspect the effective configuration for a profile.

use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::config::resolve::resolve_model_path;
use crate::config::{BaseLayer, CPU_PLACEMENT_ENV, Config, LoadedProfile};
use crate::error::output;

/// Inputs for the config inspection command.
#[derive(Debug, Clone, Copy)]
pub struct Options<'a> {
    /// Model profile to inspect. `None` inspects the discovered base file.
    pub profile: Option<&'a Path>,
    /// Base layer selection for the profile.
    pub base: BaseLayer<'a>,
    /// Model path or spec that overrides the profile selection.
    pub model: Option<&'a str>,
    /// Print the engine argument vector instead of merged YAML.
    pub print_args: bool,
}

/// Load, layer, and print the effective configuration.
pub fn exec(options: Options<'_>) -> anyhow::Result<()> {
    let mut config = Config::from_env();

    let (loaded, profile_model) = if let Some(path) = options.profile {
        let loaded = LoadedProfile::load(path, options.base)?;
        let model = match loaded.profile.apply(&mut config) {
            Ok(model) => model,
            Err(error) if options.print_args => return Err(error),
            Err(error) => {
                output::warn(&format!("configuration is not launchable yet: {error:#}"));
                None
            }
        };
        (loaded, model)
    } else {
        let path = match options.base {
            BaseLayer::Disabled => {
                anyhow::bail!("pass a profile, --base FILE, or enable base.yaml discovery")
            }
            BaseLayer::Path(path) => path.to_path_buf(),
            BaseLayer::Auto => default_base(&config)?,
        };
        let loaded = LoadedProfile::load(&path, BaseLayer::Disabled)?;
        let model = loaded.profile.apply(&mut config)?;
        (loaded, model)
    };

    let model = match options.model {
        Some(input) => Some(resolve_model_path(&config.models_dir, input)?.canonicalize()?),
        None => profile_model.map(PathBuf::from),
    };

    let layers = loaded
        .sources
        .iter()
        .map(|source| source.display().to_string())
        .collect::<Vec<_>>()
        .join(" -> ");
    output::info(&format!("layers   {layers}"));
    if let Some(model) = &model {
        output::info(&format!("model    {}", model.display()));
    }
    if let Ok(binary) = config.find_binary("llama-server") {
        output::info(&format!("engine   {}", binary.display()));
    }

    if options.print_args {
        let model = model
            .as_deref()
            .context("profile does not select a model; pass --model or add paths.model")?;
        let binary = config
            .find_binary("llama-server")
            .unwrap_or_else(|_| PathBuf::from("llama-server"));
        let flags = config.build_common_flags(model);
        let removed = if config.is_cpu_only() {
            CPU_PLACEMENT_ENV
        } else {
            &[]
        };
        println!("{}", render_command(&binary, &flags, &config.env, removed));
    } else {
        print!("{}", loaded.merged_yaml()?);
    }

    Ok(())
}

fn default_base(config: &Config) -> anyhow::Result<PathBuf> {
    let candidate = config.models_dir.join("base.yaml");
    if candidate.is_file() {
        Ok(candidate)
    } else {
        anyhow::bail!(
            "no base.yaml in {}; pass a profile or --base FILE",
            config.models_dir.display()
        )
    }
}

fn render_command(
    binary: &Path,
    flags: &[String],
    env: &std::collections::BTreeMap<String, String>,
    removed: &[&str],
) -> String {
    let unset = (!removed.is_empty())
        .then_some("env".to_owned())
        .into_iter()
        .chain(removed.iter().map(|key| format!("-u {key}")));
    unset
        .chain(
            env.iter()
                .filter(|(key, _)| !removed.contains(&key.as_str()))
                .map(|(key, value)| format!("{key}={}", shell_quote(value))),
        )
        .chain(
            std::iter::once(binary.display().to_string())
                .chain(flags.iter().cloned())
                .map(|argument| shell_quote(&argument)),
        )
        .collect::<Vec<_>>()
        .join(" ")
}

fn shell_quote(value: &str) -> String {
    let safe = !value.is_empty()
        && value
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "-_./:=,+".contains(character));
    if safe {
        value.to_string()
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn shell_quote_leaves_simple_values_alone() {
        assert_eq!(shell_quote("/models/a.gguf"), "/models/a.gguf");
        assert_eq!(shell_quote("q4_0"), "q4_0");
        assert_eq!(shell_quote("14,9"), "14,9");
    }

    #[test]
    fn shell_quote_escapes_spaces_and_quotes() {
        assert_eq!(shell_quote("You are helpful."), "'You are helpful.'");
        assert_eq!(shell_quote("it's"), "'it'\\''s'");
    }

    #[test]
    fn render_command_prefixes_env_assignments() {
        let mut env = std::collections::BTreeMap::new();
        env.insert("QWEN4_ANTI_SPIRAL".to_string(), "1".to_string());
        env.insert("CUSTOM".to_string(), "hello world".to_string());
        let rendered = render_command(
            Path::new("/usr/bin/llama-server"),
            &["-m".to_string(), "/models/a.gguf".to_string()],
            &env,
            &[],
        );
        assert_eq!(
            rendered,
            "CUSTOM='hello world' QWEN4_ANTI_SPIRAL=1 /usr/bin/llama-server -m /models/a.gguf"
        );
    }
}
