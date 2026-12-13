Release 0.2.3.

## Highlights

- Shared configuration layer: keep machine defaults in `base.yaml` and let each
  model profile state only what differs. Profiles are discovered beside the
  profile, loaded with `--base FILE`, from `$LLAMA_CONFIG_DIR`, or chained with
  `extends:`.
- `llama config [FILE] [--args]` prints the merged configuration and the exact
  engine argv that will be launched.
- New typed `engine`, `speculative`, `vision`, and `lora` sections, `paths.model`
  resolution, `gpu_layers: auto`, and explicit `-fa on`.
- `extra_args` now merges by flag, with `extra_args_remove` to override a single
  flag without repeating the whole block.

## Install

```bash
sudo pacman -U llama.rs-0.2.3-1-x86_64.pkg.tar.zst
```

## Package

- Package: `llama.rs`
- Version: `0.2.3-1`
- Architecture: `x86_64`
- Installs: `/usr/bin/llama`
- Package group: `tc`

The package belongs to the `tc` group. To hold these locally built packages at their
installed version, add this to `/etc/pacman.conf`:

```ini
IgnoreGroup = tc
```

## Contents

- Installs the `llama` client to `/usr/bin`.
- `llama-server` and `llama-cli` are provided separately by llama.cpp.

## Notes

Install `llama-server`/`llama-cli` from llama.cpp separately; the package only ships
the client. See [CHANGELOG.md](CHANGELOG.md) for the full change list.
