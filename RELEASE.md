## Profile environment variables

llama.rs 0.3.1 adds an `env:` mapping to YAML execution profiles so model-specific
runtime knobs (such as `QWEN4_LOOP_ADAPTER` or `QWEN4_ANTI_SPIRAL`) live in the
profile instead of wrapper shell commands.

### What's new

- Declare child-process environment variables under `env:` in any YAML profile or
  shared base layer. Entries are passed to `llama-server` (both `serve` and
  `daemon`) and `llama-cli` (`run`).
- `env:` merges key-by-key across `extends:` layers. Set a key to `null` in a
  child profile to clear an inherited variable.
- Setting `env.LLAMA_LOG_VERBOSITY` overrides the default `"0"` suppression.
- Invalid entries are rejected at load time (empty keys, keys containing `=` or
  NUL bytes, and values containing NUL bytes).
- `llama config <profile> --args` prefixes shell-quoted `KEY=VALUE` assignments
  so the printed command remains directly copy-pasteable.

### Example

```yaml
env:
  QWEN4_LOOP_ADAPTER: /path/to/qwen4_loop_adapter_v2.2.bin
  QWEN4_ANTI_SPIRAL: "1"
```

### Getting started

Install the Arch Linux x86-64 package from this release or build the source
archive with Rust 1.100.1 or newer.

```sh
sudo pacman -U llama.rs-0.3.1-1-x86_64.pkg.tar.zst
```

### Upgrade notes

All existing profiles and `llama serve` / `llama daemon` commands continue to
work unchanged. Quote numeric and boolean env values as strings in YAML (for
example `"1"`).

[Full changelog](https://github.com/delfianto/llama.rs/compare/v0.3.0...v0.3.1)
