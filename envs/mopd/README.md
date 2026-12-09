# MOPD Environment (verl + vLLM)

MOPD ([docs/mopd.md](../../docs/mopd.md)) uses an isolated Python 3.12 environment (`torch 2.11.0+cu130`, `vLLM 0.22.1`, `transformers 5.14.1`, `ray 2.59.0`, `tfd-utils>=1.3.0`).

```bash
bash jobs/mopd/setup_env.sh
source envs/mopd/.venv/bin/activate
```

`setup_env.sh` installs the venv at `/tmp/samtok-mopd-venv` (override with `MOPD_VENV`), symlinks `envs/mopd/.venv`, and applies `third_parts/verl.patch` to `third_parts/verl` (imported via `PYTHONPATH`, not pip-installed).
