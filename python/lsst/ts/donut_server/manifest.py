"""Record what a deployment is running, and compare two such records.

A manifest is the answer to "is production running what BTS validated?". It is
captured from the environment of the process that builds it: either the shell
`donutManifest snapshot` runs in, or each coordinator as it starts, which the
server serves at GET /manifest. Saved as JSON, a validated one can be diffed
against any host afterwards. Keep them outside the checkout: an untracked file
there is itself a difference, and committing one moves HEAD.

What it records, and how the diff treats each part:

- **products**: every eups product that is set up, found from its `SETUP_*`
  variable. A tagged product is identified by its eups version, which already
  embeds a git hash. A `setup -kr` checkout reports only `LOCAL:<path>`, which
  identifies nothing, so it is identified by its git HEAD, plus a hash of its
  uncommitted changes when it is dirty. Must match.
- **stack**: the rubin-env version must match. The eups and conda paths are
  informational: the same path on two hosts is two separate installs.
- **conda** and **pip**: every package in the running interpreter's env. Must
  match. `pip` holds only what was installed into the env by something other
  than conda, which is the drift a matching rubin-env version would not show.
- **baseline**: the content hash of the file DONUT_SERVER_BASELINE_CONFIG
  resolves to. Must match; where it lives is informational.
- **env**: the DONUT_SERVER_* variables, minus anything secret-looking.
  Informational, since paths and repos legitimately differ between hosts.
- **config**: the hash of the task's full config dump, from a server only. It
  is what the baseline resolved to on top of ts_wep's defaults, so it catches a
  default that changed under an unchanged baseline file. Must match when both
  sides have it; a shell snapshot, or a server that has not prepared an
  exposure yet, has none, and the diff says it was not compared.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import socket
import subprocess
import sys
import sysconfig
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional

from lsst.ts.donut_server import endpoint

SCHEMA = 1

FETCH_TIMEOUT_S = 30.0

MISMATCH = "mismatch"
INFO = "info"

# Part of rubin-env rather than the stack, and LOCAL: without being a checkout,
# so it would only ever show up as an unverifiable product.
_SKIP_PRODUCTS = {"eups"}

# Manifests are meant to be saved and shared, and DONUT_SERVER_TOKEN is
# exactly the kind of variable that would otherwise end up in one.
_SECRET_RE = re.compile(r"TOKEN|SECRET|PASS|KEY", re.IGNORECASE)

# Untracked files up to this size are hashed; larger ones are identified by
# size alone. Code never comes this big, and a data file left in a checkout
# must not cost every coordinator start a read of it.
UNTRACKED_HASH_MAX_BYTES = 4 * 1024 * 1024

# The longest a coordinator's capture may take. It runs ahead of the hello the
# front-end waits server.HELLO_TIMEOUT_S (120 s) for, so a slow filesystem
# must cost the manifest, never the flight. The CLI passes no limit.
CAPTURE_TIMEOUT_S = 30.0


# --- capture -----------------------------------------------------------------


def parse_setup_var(value: str) -> Optional[tuple[str, str]]:
    """Split an eups SETUP_* value into (product, version).

    The value looks like `ts_wep LOCAL:/path/to/ts_wep -f Linux64 -Z (none)`.
    Returns None for anything not of that shape.
    """
    parts = value.split()
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


def _remaining(deadline: Optional[float]) -> Optional[float]:
    """Seconds left before `deadline` (a time.monotonic()), None if unlimited.

    Raises TimeoutError once it has passed.
    """
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("manifest capture ran out of time")
    return left


def _git(path: str, *args: str, deadline: Optional[float] = None) -> bytes:
    try:
        return subprocess.run(
            ["git", "-C", path, *args],
            check=True,
            capture_output=True,
            timeout=_remaining(deadline),
        ).stdout
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"manifest capture ran out of time in git {args[0]}") from exc


def _sha256_file(path: str) -> str:
    # A symlink is hashed by its target, which is what git would record.
    if os.path.islink(path):
        return hashlib.sha256(os.readlink(path).encode()).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _untracked_id(path: str, deadline: Optional[float]) -> str:
    """An untracked file's identity: its sha256, or `size:<bytes>` if large."""
    _remaining(deadline)
    if not os.path.islink(path):
        size = os.path.getsize(path)
        if size > UNTRACKED_HASH_MAX_BYTES:
            return f"size:{size}"
    return _sha256_file(path)


def git_state(path: str, deadline: Optional[float] = None) -> Optional[dict]:
    """HEAD, branch and uncommitted changes of the checkout at `path`.

    None if `path` is not inside a git work tree. Untracked files count as
    changes -- a new module is as much a code change as an edited one -- but
    ignored ones do not, so build products and data trees stay out. A large
    untracked file is identified by its size only; see
    UNTRACKED_HASH_MAX_BYTES.

    Raises TimeoutError if `deadline` (a time.monotonic()) passes first.
    """
    try:
        top = _git(path, "rev-parse", "--show-toplevel", deadline=deadline).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    head = _git(top, "rev-parse", "HEAD", deadline=deadline).decode().strip()
    branch = _git(top, "rev-parse", "--abbrev-ref", "HEAD", deadline=deadline).decode().strip()
    diff = _git(top, "diff", "HEAD", "--binary", deadline=deadline)
    names = _git(top, "ls-files", "--others", "--exclude-standard", "-z", deadline=deadline)
    untracked = {
        name: _untracked_id(os.path.join(top, name), deadline)
        for name in names.decode().split("\0")
        if name
    }
    return {
        "head": head,
        "branch": branch,
        "dirty": bool(diff) or bool(untracked),
        "diff_sha256": hashlib.sha256(diff).hexdigest() if diff else None,
        "untracked": untracked,
    }


def capture_products(environ: Mapping[str, str], deadline: Optional[float] = None) -> dict:
    """One record per set-up eups product, keyed by product name."""
    products = {}
    for key, value in environ.items():
        if not key.startswith("SETUP_"):
            continue
        parsed = parse_setup_var(value)
        if parsed is None:
            continue
        name, version = parsed
        if name in _SKIP_PRODUCTS:
            continue
        if version.startswith("LOCAL:"):
            path = version[len("LOCAL:"):]
            products[name] = {"source": "local", "dir": path, "git": git_state(path, deadline)}
        else:
            products[name] = {
                "source": "eups",
                "version": version,
                "dir": environ.get(f"{name.upper()}_DIR"),
            }
    return dict(sorted(products.items()))


def capture_conda(prefix: str) -> dict:
    """Every conda package in the env at `prefix`, as "version build".

    Read from the conda-meta filenames rather than the JSON inside them,
    which lists every installed file and makes a full read take seconds. Conda
    forbids hyphens in versions and build strings, so the last two hyphens
    split cleanly even for names that contain them.
    """
    meta = os.path.join(prefix, "conda-meta")
    if not os.path.isdir(meta):
        return {}
    packages = {}
    for fname in os.listdir(meta):
        if not fname.endswith(".json"):
            continue
        parts = fname[: -len(".json")].rsplit("-", 2)
        if len(parts) == 3:
            name, version, build = parts
            packages[name] = f"{version} {build}"
    return dict(sorted(packages.items()))


def capture_pip(site_packages: str) -> dict:
    """Python distributions in `site_packages` that conda did not install."""
    packages = {}
    for dist in importlib.metadata.distributions(path=[site_packages]):
        installer = (dist.read_text("INSTALLER") or "").strip()
        if installer != "conda":
            packages[dist.metadata["Name"]] = dist.version
    return dict(sorted(packages.items()))


def capture_baseline(environ: Mapping[str, str]) -> Optional[dict]:
    path = environ.get("DONUT_SERVER_BASELINE_CONFIG")
    if not path:
        return None
    resolved = os.path.realpath(path)
    try:
        sha256 = _sha256_file(resolved)
    except OSError as exc:
        return {"path": path, "resolved": resolved, "sha256": None, "error": str(exc)}
    return {"path": path, "resolved": resolved, "sha256": sha256}


def capture(
    environ: Optional[Mapping[str, str]] = None,
    prefix: Optional[str] = None,
    site_packages: Optional[str] = None,
    timeout: Optional[float] = None,
) -> dict:
    """Build a manifest of the calling process's environment.

    The defaults describe the running interpreter, which is the point: each
    coordinator calls this as it starts, to report the code it actually loaded.
    The arguments exist so the tests can point it at something else.

    `config` is always None here. Only a server knows the task's resolved
    config, and `combine` fills it in from there.

    With `timeout`, raises TimeoutError rather than run past it. Only the
    checkouts can be slow, so only they are bounded.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    environ = os.environ if environ is None else environ
    prefix = sys.prefix if prefix is None else prefix
    site_packages = sysconfig.get_paths()["purelib"] if site_packages is None else site_packages
    conda = capture_conda(prefix)
    return {
        "schema": SCHEMA,
        "source": {"kind": "shell"},
        "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "stack": {
            "rubin_env": conda.get("rubin-env"),
            "conda_prefix": prefix,
            "eups_path": environ.get("EUPS_PATH"),
        },
        "products": capture_products(environ, deadline),
        "conda": conda,
        "pip": capture_pip(site_packages),
        "baseline": capture_baseline(environ),
        "env": {
            k: v
            for k, v in sorted(environ.items())
            # DONUT_SERVER_DIR is eups's product dir, already in `products`.
            if k.startswith("DONUT_SERVER_") and k != "DONUT_SERVER_DIR" and not _SECRET_RE.search(k)
        },
        "config": None,
    }


def combine(flights: list[dict]) -> tuple[Optional[dict], list[str]]:
    """One manifest for a server, from its flights' entries in GET /manifest.

    Returns `(manifest, problems)`. The manifest is None whenever `problems` is
    not empty: flights that loaded different code, or hold different configs,
    are not one deployment, and a merged record would describe no real
    process. Pass a single flight's entry to describe just that flight.

    Each entry carries the manifest its coordinator captured at startup, and
    the config it was last prepared with. Only current ones count: a manifest
    from before the flight's last restart describes a process that is gone.
    """
    problems = []
    current = []
    for f in flights:
        if f.get("manifest") is None or f.get("manifest_generation") != f.get("generation"):
            why = f.get("manifest_error") or f"no current manifest (state {f.get('state')})"
            problems.append(f"flight {f['index']}: {why}")
        else:
            current.append(f)
    if not current:
        return None, problems or ["the server has no flights"]

    base = current[0]
    for f in current[1:]:
        for d in diff(base["manifest"], f["manifest"]):
            if d.severity == MISMATCH:
                problems.append(
                    f"flight {f['index']} differs from flight {base['index']}: "
                    f"{d.section} {d.name}: {d.detail}"
                )

    configs = [f["config"] for f in current if f.get("config") and not f["config"]["stale"]]
    shas = sorted({c["dump_sha256"] for c in configs})
    if len(shas) > 1:
        problems.append(f"flights hold different configs: {', '.join(_short(s) for s in shas)}")

    if problems:
        return None, problems
    combined = json.loads(json.dumps(base["manifest"]))
    combined["source"] = {
        "kind": "server",
        "flights": [f["index"] for f in current],
        "generations": [f["generation"] for f in current],
    }
    combined["config"] = (
        {"dump_sha256": shas[0], "overrides": configs[0]["overrides"]} if shas else None
    )
    return combined, []


# --- diff --------------------------------------------------------------------


@dataclass(frozen=True)
class Difference:
    section: str
    name: str
    severity: str  # MISMATCH or INFO
    detail: str


def _short(sha: Optional[str]) -> str:
    return sha[:12] if sha else "-"


def _git_desc(git: Optional[dict]) -> str:
    if git is None:
        return "not a git checkout"
    desc = f"{_short(git['head'])} ({git['branch']})"
    if git["dirty"]:
        desc += f", dirty: diff {_short(git['diff_sha256'])}, {len(git['untracked'])} untracked"
    return desc


def _git_change(ga: dict, gb: dict) -> str:
    """What differs between two checkouts, as specifically as is known.

    On the same HEAD the two one-line descriptions can read identically -- the
    same counts, different contents -- so name what actually changed instead.
    """
    if ga["head"] != gb["head"]:
        return f"{_git_desc(ga)} -> {_git_desc(gb)}"
    parts = [f"same HEAD {_short(ga['head'])}"]
    if ga["diff_sha256"] != gb["diff_sha256"]:
        parts.append(f"uncommitted diff {_short(ga['diff_sha256'])} -> {_short(gb['diff_sha256'])}")
    ua, ub = ga["untracked"], gb["untracked"]
    changed = sorted(f for f in ua.keys() | ub.keys() if ua.get(f) != ub.get(f))
    if changed:
        parts.append("untracked differ: " + ", ".join(changed))
    return "; ".join(parts)


def _diff_product(name: str, a: dict, b: dict) -> list[Difference]:
    out = []
    if a["source"] != b["source"]:
        da = a["version"] if a["source"] == "eups" else _git_desc(a["git"])
        db = b["version"] if b["source"] == "eups" else _git_desc(b["git"])
        return [Difference("products", name, MISMATCH, f"{a['source']} {da} -> {b['source']} {db}")]
    if a["source"] == "eups":
        if a["version"] != b["version"]:
            out.append(Difference("products", name, MISMATCH, f"{a['version']} -> {b['version']}"))
    else:
        ga, gb = a["git"], b["git"]
        if ga is None or gb is None:
            # A LOCAL: product that is not a checkout cannot be identified, so
            # it cannot be shown to match either.
            out.append(Difference("products", name, MISMATCH, f"{_git_desc(ga)} -> {_git_desc(gb)}"))
        else:
            same_code = (
                ga["head"] == gb["head"]
                and ga["diff_sha256"] == gb["diff_sha256"]
                and ga["untracked"] == gb["untracked"]
            )
            if not same_code:
                out.append(Difference("products", name, MISMATCH, _git_change(ga, gb)))
            elif ga["branch"] != gb["branch"]:
                out.append(Difference("products", name, INFO, f"branch {ga['branch']} -> {gb['branch']}"))
    if a.get("dir") != b.get("dir"):
        out.append(Difference("products", name, INFO, f"dir {a.get('dir')} -> {b.get('dir')}"))
    return out


def _diff_flat(section: str, a: dict, b: dict, severity: str) -> list[Difference]:
    out = []
    for key in sorted(a.keys() | b.keys()):
        va, vb = a.get(key), b.get(key)
        if va != vb:
            out.append(Difference(section, key, severity, f"{va or '(absent)'} -> {vb or '(absent)'}"))
    return out


def _override_content(overrides: list[dict]) -> list[dict]:
    return [{k: v for k, v in o.items() if k != "name"} for o in overrides]


def diff(a: dict, b: dict) -> list[Difference]:
    """Every difference between manifests `a` and `b`, in report order."""
    if a.get("schema") != b.get("schema"):
        return [Difference("schema", "schema", MISMATCH, f"{a.get('schema')} -> {b.get('schema')}")]
    out = []

    sa, sb = a["stack"], b["stack"]
    if sa["rubin_env"] != sb["rubin_env"]:
        out.append(Difference("stack", "rubin_env", MISMATCH, f"{sa['rubin_env']} -> {sb['rubin_env']}"))
    for key in ("conda_prefix", "eups_path"):
        if sa[key] != sb[key]:
            out.append(Difference("stack", key, INFO, f"{sa[key]} -> {sb[key]}"))

    pa, pb = a["products"], b["products"]
    for name in sorted(pa.keys() | pb.keys()):
        if name not in pb:
            out.append(Difference("products", name, MISMATCH, "set up only in A"))
        elif name not in pa:
            out.append(Difference("products", name, MISMATCH, "set up only in B"))
        else:
            out.extend(_diff_product(name, pa[name], pb[name]))

    out.extend(_diff_flat("conda", a["conda"], b["conda"], MISMATCH))
    out.extend(_diff_flat("pip", a["pip"], b["pip"], MISMATCH))

    ba, bb = a["baseline"], b["baseline"]
    if (ba is None) != (bb is None):
        detail = f"{'set' if ba else 'unset'} -> {'set' if bb else 'unset'}"
        out.append(Difference("baseline", "baseline", MISMATCH, detail))
    elif ba is not None:
        if ba["sha256"] is None or ba["sha256"] != bb["sha256"]:
            out.append(
                Difference(
                    "baseline", "sha256", MISMATCH,
                    f"{ba.get('error') or _short(ba['sha256'])} ({ba['resolved']}) -> "
                    f"{bb.get('error') or _short(bb['sha256'])} ({bb['resolved']})",
                )
            )
        if ba["resolved"] != bb["resolved"]:
            out.append(Difference("baseline", "resolved", INFO, f"{ba['resolved']} -> {bb['resolved']}"))

    out.extend(_diff_flat("env", a["env"], b["env"], INFO))

    # .get: a manifest from before the config section existed has neither key.
    ca, cb = a.get("config"), b.get("config")
    if ca and cb:
        if ca["dump_sha256"] != cb["dump_sha256"]:
            detail = f"{_short(ca['dump_sha256'])} -> {_short(cb['dump_sha256'])}"
            out.append(Difference("config", "dump_sha256", MISMATCH, detail))
        # Without `name`: for the baseline that is the file's absolute path,
        # which differs between hosts holding the same file.
        if _override_content(ca["overrides"]) != _override_content(cb["overrides"]):
            detail = f"{len(ca['overrides'])} -> {len(cb['overrides'])} overrides"
            out.append(Difference("config", "overrides", INFO, detail))
    elif ca or cb:
        # Not a mismatch, but never silent either: a "MATCH" that skipped the
        # config should say so.
        missing = "A" if cb else "B"
        out.append(
            Difference(
                "config", "dump_sha256", INFO,
                f"not compared: {missing} has no config (a shell snapshot, or a "
                "server that has not prepared an exposure yet)",
            )
        )
    return out


def format_report(a: dict, b: dict, label_a: str, label_b: str, diffs: list[Difference]) -> str:
    def where(m: dict) -> str:
        kind = (m.get("source") or {}).get("kind", "shell")
        return f"{m['host']['hostname']}, {kind}, {m['captured_at']}"

    lines = [f"A: {label_a}  ({where(a)})", f"B: {label_b}  ({where(b)})", ""]
    section = None
    for d in diffs:
        if d.section != section:
            section = d.section
            lines.append(section)
        tag = "MISMATCH" if d.severity == MISMATCH else "info    "
        lines.append(f"  {tag}  {d.name}: {d.detail}")
    n_mismatch = sum(d.severity == MISMATCH for d in diffs)
    n_info = len(diffs) - n_mismatch
    if diffs:
        lines.append("")
    verdict = "MATCH" if n_mismatch == 0 else "DIFFERENT"
    lines.append(f"{verdict}: {n_mismatch} mismatches, {n_info} informational differences")
    return "\n".join(lines)


# --- CLI ---------------------------------------------------------------------


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def fetch(url: str, token: Optional[str]) -> dict:
    """GET /manifest from the server at `url`.

    The token is only needed off-host: loopback callers are exempt, which
    includes anyone coming through an ssh tunnel.
    """
    request = urllib.request.Request(url.rstrip("/") + "/manifest")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_S) as resp:
        return json.load(resp)


def _snapshot_server(args: argparse.Namespace) -> Optional[dict]:
    """The server's manifest, or None after reporting why there is none."""
    try:
        body = fetch(args.server, args.token)
    except (urllib.error.URLError, OSError) as exc:
        print(f"could not fetch {args.server}/manifest: {exc}", file=sys.stderr)
        return None
    if args.flight is None:
        combined, problems = body["manifest"], body["problems"]
    else:
        chosen = [f for f in body["flights"] if f["index"] == args.flight]
        if not chosen:
            print(f"no flight {args.flight}; have {[f['index'] for f in body['flights']]}", file=sys.stderr)
            return None
        combined, problems = combine(chosen)
    if combined is None:
        print("the server's flights do not make one manifest:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        if args.flight is None and len(body["flights"]) > 1:
            print("use --flight N to record one flight on its own", file=sys.stderr)
    return combined


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="donutManifest.py",
        description="Record the deployed environment, or compare two records.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser(
        "snapshot",
        help="Write a manifest of this shell's environment, or of a running server.",
        description="Write a manifest of this shell's environment, or with "
        "--server, of what a running server's coordinators loaded. Exit 2 if the "
        "server cannot give one.",
    )
    snap.add_argument("-o", "--output", help="Write to this file instead of stdout.")
    snap.add_argument(
        "--server",
        nargs="?",
        const=endpoint.DEFAULT_HOST,
        help=f"Read GET /manifest from this server instead (default: {endpoint.DEFAULT_HOST}).",
    )
    snap.add_argument(
        "--token",
        default=os.environ.get("DONUT_SERVER_TOKEN"),
        help="Bearer token, for a server off this host (default: $DONUT_SERVER_TOKEN).",
    )
    snap.add_argument("--flight", type=int, help="With --server, record only this flight.")
    dif = sub.add_parser(
        "diff",
        help="Compare two manifests; exit 1 on any mismatch.",
        description="Compare manifest B against A (usually the validated one). "
        "Exit 0 if nothing must-match differs, 1 if something does.",
    )
    dif.add_argument("a", help="Reference manifest, e.g. the validated BTS one.")
    dif.add_argument("b", help="Manifest to check against it.")
    args = parser.parse_args(argv)

    if args.command == "snapshot":
        if args.flight is not None and args.server is None:
            parser.error("--flight needs --server")
        m = capture() if args.server is None else _snapshot_server(args)
        if m is None:
            return 2
        text = json.dumps(m, indent=1, sort_keys=True) + "\n"
        if args.output:
            with open(args.output, "w") as f:
                f.write(text)
        else:
            sys.stdout.write(text)
        return 0

    a, b = _load(args.a), _load(args.b)
    diffs = diff(a, b)
    print(format_report(a, b, args.a, args.b, diffs))
    return 1 if any(d.severity == MISMATCH for d in diffs) else 0
