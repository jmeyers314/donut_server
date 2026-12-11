# Server baseline configs

Each `.py` file here is a pipetask-style `DonutBlitzCornerConfig` override file. The server applies
whichever one `current.py` points at to every exposure, and a request's own `-c`/`-C` overrides
apply after it. `DONUT_SERVER_BASELINE_CONFIG` names `current.py` (see `../setup.sh`).

## Switch configs

Repoint the link, then tell the server to re-read it. No restart is needed.

```zsh
ln -sfn unpaired.py current.py
curl -sS -X POST http://127.0.0.1:28861/admin/baseline/reload
```

The reload is checked before it takes effect. If the server rejects the file (400) or cannot read
it (409), it keeps running on the previous config, so fix the file and reload again.

## Reset to defaults

Point the link at an empty file, which means no baseline at all:

```zsh
touch defaults.py                  # once, if it does not exist yet
ln -sfn defaults.py current.py
curl -sS -X POST http://127.0.0.1:28861/admin/baseline/reload
```

## Check what is running

```zsh
curl -s http://127.0.0.1:28861/health | jq .baseline
```

`resolved` is the file in use. `on_disk_changed: true` means the link or the file has changed since
the last reload, so the server is not running what is on disk yet. The dashboard shows the same, as
a "reload pending" chip.

More detail is in the main README, under "Server baseline".
