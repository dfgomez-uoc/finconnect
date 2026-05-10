# release

## build_release_package.py

Builds the public release tree under `dist/finconnect_system/` from
the working repo. The script copies an explicit allowlist of paths,
applies global exclusion patterns (`__pycache__`, `.DS_Store`, log
and backup files), validates that no internal-only path slipped in,
and writes a `MANIFEST.txt` with the SHA-256 and size of every
bundled file.

The allowlist inside the script is the single source of truth for
what ships. Update it in lockstep with new artefacts under `data/`
or new public documentation under `docs/release/`.
