Initial proper Arch Linux package release.

## Install

```bash
sudo pacman -U llama.rs-0.2.3-1-x86_64.pkg.tar.zst
```

## Package

- Package: `llama.rs`
- Version: `0.2.3-1`
- Architecture: `x86_64`
- Installs: /usr/bin/llama
- Package group: `tc`

The package belongs to the `tc` group. To hold these locally built packages at their
installed version, add this to `/etc/pacman.conf`:

```ini
IgnoreGroup = tc
```

## Changes

- Arch package builds from the tagged source archive.
- No functional client changes.

## Contents

- Installs the `llama` client to `/usr/bin`.
- `llama-server` and `llama-cli` are provided separately by llama.cpp.

## Notes

Install `llama-server`/`llama-cli` from llama.cpp separately; the package only ships the client.
