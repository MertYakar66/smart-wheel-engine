#!/usr/bin/env python3
"""The data manifest — the contract between the desktop data root, the backup and git.

``data/DATA_MANIFEST.json`` lists every dataset the engine owns: repository-
relative path, byte size and sha256. It was first generated from the git
objects themselves (2026-09-18: the tracked ``data/`` tree on ``main``, the 13
deep-history slices on ``deep-history/bloomberg-raw`` and the 15 day-bot tick
files on ``claude/daybot-bloomberg-pull``), so it is the exact checklist a
data root must satisfy before anything is removed from git (DECISIONS.md D31).
The two branches other than ``main`` named here, and two more data branches
(``backup/drive-tier-c-2026-07-22`` and ``data/drive-migration``), were deleted
from GitHub on 2026-10-09 (D31 step 6); ``main`` was not. Their commits are in
the full-history bundle,
``data_archive/git/smart-wheel-engine-all-refs-2026-09-23.bundle``, kept in the
data root and in Drive's ``swe-data/``.

Usage (from the repository root, or anywhere with ``--manifest``)::

    python scripts/data_manifest.py check  --root D:\\smart-wheel-data   # 0 missing / 0 mismatched → exit 0
    python scripts/data_manifest.py census --root D:\\smart-wheel-data   # what is present, by dataset group
    python scripts/data_manifest.py build  --root D:\\smart-wheel-data --out data/DATA_MANIFEST.json
    python scripts/data_manifest.py check  --root .  --group deep          # only one dataset group
    python scripts/data_manifest.py materialize --root D:\\smart-wheel-data --repo D:\\swe-history.git  # copy git-held files into the root

``materialize`` fills a root from the git objects the manifest names
(``git_sources``: branch → commit). It only ever *creates* files that are
missing from the root — an existing file is never overwritten, a mismatching one
is reported — and it verifies every byte it writes against the manifest sha256.
The data branches' commits now come from the full-history bundle: restore it
into a repository of its own (``git init --bare``, then
``git fetch <bundle> "+refs/*:refs/*"``) and pass that repository as
``--repo``. ``docs/DATA_POLICY.md``'s first fill gives the commands. A fetch
from the bundle into a checkout that already holds those commits adds none of
their missing files.

``data_archive/`` holds bytes kept for the record, not read by the engine: every
distinct data file found at the tip of a branch other than ``main`` that no
other manifest row already carries, under ``data_archive/<branch>/<path>``. Such
a row names the path the bytes had in git as ``git_path`` (default: ``path``),
which is where ``materialize`` reads them from. With these rows present, a root
that passes ``check`` holds every data file any branch tip ever carried, so a
branch can be deleted without losing a dataset (DECISIONS.md D31).

``build`` also records the data *frontier* — the last date in each dated dataset
(``FRONTIER_FILES``) — so a session without the data, such as a cloud sandbox,
can still say how stale it is. The Strategist's session-open mark reads it
(``scripts/session_open.py``, DECISIONS.md D32). When a dated file is absent from
the root, the frontier recorded before is kept.

``--root`` defaults to ``SWE_DATA_ROOT`` when set, else the repository root.
``check`` exits 1 on any missing or mismatched file, 0 otherwise; ``--extra``
also lists data files present under the root that the manifest does not know.
Pure standard library; no network.

**The private-files guard** (D29's amendment of 2026-11-17; D31 as amended by
D40; D40 point 19). Account files and credentials never enter the manifest,
whatever ``WALK_DIRS``, the skip lists or a list of paths say. A path is
private when any of its parts is (``private_reason``): a credential-named part
(a known credential file such as ``.env``, ``prod.env``, ``rclone.conf`` or
``.boto``, an SSH key name, a key or keystore suffix, a bare ``key.json``, or a
word such as "credential", "secret", "password", "token" (not "tokenizer"),
"api key", "db pass", "jwt", "bearer" or "cookies"), or an account part (the
account fence ``data_processed/ibkr/``, and any part with a word that begins
with "ibkr" or "flex", or is an account word such as "account", "broker",
"positions", "portfolio", "ledger", "nav" or "pnl", also fused with digits
("positions2026"), or "pnl" inside a word ("DailyPnL"), or a phrase such as
"P&L", "profit and loss", "account summary", "activity statement", "net
liquidation" or "trade confirmation", or a tax record ("tax lots", "realized
gains", "cost basis", "wash sales", "dividends received", a 1099 with its kind
or its year such as "1099-B" or "1099_2025", or "W-8BEN"), or "pm-private" in any spelling, or an IBKR account id,
individual, advisor or demo, also fused into a longer word). A backup or a copy
is judged by its original name: ``rclone.conf.bak``, ``rclone (1).conf``,
``key - Copy.json``, ``Copy of pm-private``, ``key_backup.json`` and
``env.backup``. Names compare by the Windows case
rule, with "-", "_", "." and spaces alike. The walker never
enters a private folder, never lists a private file, and never follows a
symbolic link or a junction. ``build`` says how many paths it left out, by
reason, never their names, and refuses to write a manifest that would still
carry a private path; every command refuses a manifest that carries one. A
data file whose name only looks private is left out too: rename it. The guard
does not authorize a ``build``: that still waits for the Operator's word
(``docs/DATA_POLICY.md`` §5).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO / "data" / "DATA_MANIFEST.json"
SCHEMA = 2

# Dataset groups: a file belongs to the first group whose prefix matches.
GROUPS: tuple[tuple[str, str], ...] = (
    ("deep", "data/bloomberg/deep/"),
    ("broad_pull", "data/bloomberg/broad_pull/"),
    ("bloomberg", "data/bloomberg/"),
    ("features", "data/features/"),
    ("ticks", "data_raw/bloomberg/ticks/"),
    ("raw", "data_raw/"),
    ("processed", "data_processed/"),
    ("archive", "data_archive/"),
    ("data", "data/"),
)
# What ``build`` walks under a root (relative). Code files under data/ are skipped.
WALK_DIRS: tuple[str, ...] = ("data", "data_raw", "data_processed", "data_archive")
SKIP_SUFFIXES: tuple[str, ...] = (".py", ".md", ".pyc", ".gitkeep", ".log", ".lock")
SKIP_NAMES: tuple[str, ...] = (
    "DATA_MANIFEST.json",
    "__pycache__",
    "_locks",
    "_inventory_scan.json",
)
# Dated datasets whose last date ``build`` records as the frontier: the first
# column is an ISO date and the file has a header row.
FRONTIER_FILES: tuple[tuple[str, str], ...] = (
    ("prices", "data/bloomberg/sp500_ohlcv.csv"),
    ("iv", "data/bloomberg/sp500_vol_iv_full.csv"),
)

# The private-files guard (see the module docstring). Words are the alphanumeric
# runs of a folded name, so "-", "_", "." and spaces separate words alike; a word's
# letter runs are its letters between digits ("pnl2026q4" has "pnl" and "q").
# Credentials: a known credential file, a key or keystore suffix, or a word that
# contains a credential word, a letter run that is one of the short credential words,
# or a pair such as "api key", "private key", "access key", "auth key" or "db pass".
CREDENTIAL_NAMES: tuple[str, ...] = (
    ".env",
    ".netrc",
    "_netrc",
    ".pgpass",
    ".pypirc",
    ".npmrc",
    ".git-credentials",
    ".boto",
    "rclone.conf",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
)
CREDENTIAL_SUFFIXES: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p8",
    ".p12",
    ".pfx",
    ".jks",
    ".keystore",
    ".kdbx",
    ".ppk",
    ".gpg",
    ".age",
    ".asc",
    ".ovpn",
)
CREDENTIAL_WORDS: tuple[str, ...] = (
    "credential",
    "secret",
    "password",
    "passwd",
    "token",
    "apikey",
    "privatekey",
    "accesskey",
    "dbpass",
)
# "token" in the language-model sense ("tokenizer", "tokenise") is not a credential.
_NOT_A_CREDENTIAL: dict[str, str] = {"token": "(?!i[sz])"}
CREDENTIAL_WORD = re.compile("|".join(w + _NOT_A_CREDENTIAL.get(w, "") for w in CREDENTIAL_WORDS))
CREDENTIAL_SHORT_WORDS: tuple[str, ...] = (
    "auth",
    "oauth",
    "creds",
    "rclone",
    "pwd",
    "jwt",
    "bearer",
    "cookie",
    "cookies",
    "kubeconfig",
)
CREDENTIAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("api", "key"),
    ("private", "key"),
    ("access", "key"),
    ("auth", "key"),
    ("db", "pass"),
)
# A key or env file by its whole stem ("key.json", "keys.txt", "env.backup"), and the
# SSH key names with any suffix ("id_rsa.bak", "id_ed25519.pub").
CREDENTIAL_STEMS: tuple[str, ...] = ("key", "keys", "keyfile", "env")
CREDENTIAL_PREFIXES: tuple[str, ...] = ("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519")
# A backup or copy of a file or folder is judged by its original name, as Windows
# Explorer and backups name them: "rclone.conf.bak", "rclone (1).conf",
# "key - Copy.json", "Copy of .pgpass", "key_backup.json" and "pm-private-backup"
# as the names they copy.
BACKUP_DECORATION = re.compile(
    r"(?:\.(?:bak|old|orig|backup|save|tmp)|~)+$"
    r"|\s*\(\d+\)"
    r"|\s+-\s+copy\b"
    r"|^copy\s+of\s+"
    r"|[-_]backup\b"
)
# Account files: the account fence is data_processed/ibkr/ (D40). A letter run that
# begins with "ibkr" or "flex" or is one of the account words, so also when fused
# with digits ("positions2026", "pnl2026q4"); an account pair ("P&L"); an account
# phrase, matched with the separators taken out ("profit and loss",
# "ActivityStatement", "pm-private" in any spelling, a private folder that is never
# under the root); or an IBKR account id ("U", "DU", "F" or "DF" and digits:
# individual, demo, advisor and demo-advisor accounts), also when fused into a
# longer word after a digit ("statement20260101u1234567"). Words that ordinary
# market or fundamentals data also uses ("trades", "orders", "statement", "balance",
# "margin", "holding", "transactions", "session") are not account words.
ACCOUNT_PREFIXES: tuple[str, ...] = ("ibkr", "flex")
ACCOUNT_WORDS: tuple[str, ...] = (
    "account",
    "accounts",
    "brokerage",
    "broker",
    "brokers",
    "tws",
    "ib",
    "position",
    "positions",
    "holdings",
    "portfolio",
    "portfolios",
    "ledger",
    "ledgers",
    "balances",
    "statements",
    "nav",
    "pnl",
    "fills",
    "executions",
)
ACCOUNT_PAIRS: tuple[tuple[str, str], ...] = (("p", "l"),)
ACCOUNT_PHRASES: tuple[str, ...] = (
    "pmprivate",
    "interactivebrokers",
    "profitandloss",
    "profitloss",
    "activitystatement",
    "portfolioanalyst",
    "netliquidation",
    "tradeconfirmation",
    "accountsummary",
    "dividendsreceived",
    "dividendreceived",
    "taxlot",
    "realizedgain",
    "costbasis",
    "washsale",
    "w8ben",
)
# Inside a letter run: "pnl", which no English word holds ("DailyPnL", "realizedpnl").
ACCOUNT_RUN_PARTS: tuple[str, ...] = ("pnl",)
# US tax forms of an account: "1099-B", "1099b", "1099-DIV", "1099s", "1099 tax", or a 1099
# beside a year ("1099_2025", "2025_1099"); "Form1099" counts as "1099". A bare "1099" is
# not refused.
TAX_FORM_KINDS: tuple[str, ...] = (
    "b",
    "div",
    "int",
    "misc",
    "oid",
    "composite",
    "k",
    "nec",
    "r",
    "s",
    "tax",
)
TAX_YEAR = re.compile(r"(?:19|20)\d\d")
ACCOUNT_ID = re.compile(r"d?[uf]\d{6,9}")
ACCOUNT_ID_FUSED = re.compile(r"(?<![a-z])d?[uf]\d{7,8}(?!\d)")
# A Windows junction's reparse tag, as scripts/drive_consolidate.py defines it.
JUNCTION_TAG = 0xA0000003


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def last_date_of(path: Path) -> str | None:
    """The latest ISO date (YYYY-MM-DD) in the first column of a headed CSV."""
    best = ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        next(fh, None)
        for line in fh:
            d = line.split(",", 1)[0].strip()
            if len(d) == 10 and d[4] == "-" and d[7] == "-" and d > best:
                best = d
    return best or None


def group_of(rel: str) -> str:
    for name, prefix in GROUPS:
        if rel.startswith(prefix):
            return name
    return "other"


def _fold(name: str) -> str:
    """A name as Windows compares it (NTFS upcases, as scripts/drive_consolidate.py's
    _fold), with compatibility forms such as full-width letters made plain first."""
    return unicodedata.normalize("NFKC", name).upper().casefold()


def _words(name: str) -> list[str]:
    """The alphanumeric runs of a folded name: "-", "_", "." and spaces separate alike."""
    return [w for w in re.split(r"[^0-9a-z]+", name) if w]


def _part_reason(part: str) -> str | None:
    """The reason ("credential" or "account") one folder or file name is private, or None."""
    name = _fold(part).rstrip(" .")
    base = BACKUP_DECORATION.sub("", name).rstrip(" .")  # a backup or copy as its original
    words, base_words = _words(name), _words(base)
    runs = [r for w in words for r in re.findall(r"[a-z]+", w)]  # "positions2026" -> "positions"
    pairs = list(zip(words, words[1:], strict=False))  # each word with the next
    joined = ("".join(words), "".join(base_words))  # "pm-private (1)" -> "pmprivate1", "pmprivate"
    tax_words = [re.sub(r"^form(?=1099)", "", w) for w in words]  # "form1099" -> "1099"
    tax_pairs = list(zip(tax_words, tax_words[1:], strict=False))
    if (
        any(n in CREDENTIAL_NAMES or n.startswith(".env.") for n in (name, base))
        or any(n.endswith(".env") or n.endswith(CREDENTIAL_SUFFIXES) for n in (name, base))
        or base.startswith(CREDENTIAL_PREFIXES)
        or (len(base_words) <= 2 and bool(base_words) and base_words[0] in CREDENTIAL_STEMS)
        or any(CREDENTIAL_WORD.search(w) for w in words)
        or any(r in CREDENTIAL_SHORT_WORDS for r in runs)
        or any(pair in CREDENTIAL_PAIRS for pair in pairs)
    ):
        return "credential"
    if (
        any(p in j for j in joined for p in ACCOUNT_PHRASES)
        or any(r.startswith(ACCOUNT_PREFIXES) for r in runs)
        or any(r in ACCOUNT_WORDS for r in runs)
        or any(part in r for r in runs for part in ACCOUNT_RUN_PARTS)
        or any(pair in ACCOUNT_PAIRS for pair in pairs)
        or any(w.removeprefix("1099") in TAX_FORM_KINDS for w in tax_words if w.startswith("1099"))
        or any(a == "1099" and b in TAX_FORM_KINDS for a, b in tax_pairs)
        or any(
            "1099" in (a, b) and TAX_YEAR.fullmatch(b if a == "1099" else a) for a, b in tax_pairs
        )
        or any(ACCOUNT_ID.fullmatch(w) for w in words)
        or ACCOUNT_ID_FUSED.search(name) is not None
    ):
        return "account"
    return None


def private_reason(rel: str) -> str | None:
    """Why a path relative to the root must stay out of the manifest, or None.

    Every part is checked, the folders and the file alike, and "/" and "\\"
    separate parts alike: one private part makes the whole path private.
    """
    for part in re.split(r"[\\/]+", rel):
        reason = _part_reason(part) if part else None
        if reason:
            return reason
    return None


def _is_link(path: str) -> bool:
    """A symbolic link, or on Windows a junction (as scripts/drive_consolidate.py's
    _is_link): never followed. os.path.isjunction is Python 3.12's; on 3.11 a
    junction is known by its reparse tag, which os.lstat reports on Windows."""
    if os.path.islink(path):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        return bool(isjunction(path))
    try:
        return getattr(os.lstat(path), "st_reparse_tag", 0) == JUNCTION_TAG
    except OSError:
        return False


def load_manifest(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    if m.get("schema") != SCHEMA:
        raise SystemExit(f"manifest schema {m.get('schema')!r} != {SCHEMA} ({path})")
    private = sum(1 for f in m.get("files", []) if private_reason(str(f.get("path", ""))))
    if private:
        raise SystemExit(
            f"manifest {path} carries {private} private path(s) (account or credential; "
            "names not shown): remove those rows before using it (the guard, D40 point 19)"
        )
    return m


def resolve_root(arg: str | None) -> Path:
    raw = arg or os.environ.get("SWE_DATA_ROOT", "").strip()
    return (Path(raw).expanduser() if raw else REPO).resolve()


def iter_root_files(root: Path, left_out: dict[str, int] | None = None):
    """Yield (path relative to the root, path) for each data file under WALK_DIRS.

    The guard has the last word over every folder and file the other rules keep:
    a private folder is never entered, a private file is never yielded, and a link
    or junction, folder or file, is never followed or yielded, whatever WALK_DIRS
    names. Each one left out is counted in ``left_out`` by reason ("credential",
    "account", "link"); its name is never recorded.
    """
    counts = left_out if left_out is not None else {}

    def refused(path: str, rel: str) -> bool:
        reason = private_reason(rel) or ("link" if _is_link(path) else None)
        if reason:
            counts[reason] = counts.get(reason, 0) + 1
        return reason is not None

    for top in WALK_DIRS:
        base = root / top
        if refused(str(base), top) or not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            rel_dir = Path(dirpath).relative_to(root).as_posix()
            dirnames[:] = [
                d
                for d in dirnames
                if d not in SKIP_NAMES and not refused(os.path.join(dirpath, d), f"{rel_dir}/{d}")
            ]
            for fn in sorted(filenames):
                if fn in SKIP_NAMES or fn.endswith(SKIP_SUFFIXES):
                    continue
                if refused(os.path.join(dirpath, fn), f"{rel_dir}/{fn}"):
                    continue
                p = Path(dirpath) / fn
                yield p.relative_to(root).as_posix(), p


def _guard_line(left_out: dict[str, int]) -> str:
    """What the guard left out, by reason, never by name."""
    total = sum(left_out.values())
    detail = ", ".join(f"{reason} {n}" for reason, n in sorted(left_out.items()))
    return f"guard: left out {total} path(s)" + (f" ({detail}; names not shown)" if total else "")


def cmd_build(args: argparse.Namespace) -> int:
    root = resolve_root(args.root)
    out = Path(args.out) if args.out else DEFAULT_MANIFEST
    previous = _load_previous(out)
    prev_files = {f["path"]: f for f in previous.get("files", [])}
    files = []
    left_out: dict[str, int] = {}
    for rel, p in iter_root_files(root, left_out):
        row = {
            "path": rel,
            "size": p.stat().st_size,
            "sha256": sha256_of(p),
            "group": group_of(rel),
        }
        before = prev_files.get(rel)
        if before and before.get("sha256") == row["sha256"] and before.get("git_source"):
            row["git_source"] = before["git_source"]  # ledger: still the bytes git once held
            if before.get("git_path"):
                row["git_path"] = before["git_path"]
        files.append(row)
    files.sort(key=lambda r: r["path"])
    carried = sum(1 for f in files if private_reason(f["path"]))
    if carried:  # the walker left a private path in: refuse, and write nothing
        print(
            f"build refused: {carried} row(s) would carry a private path (names not shown); "
            f"{out} is left as it was",
            file=sys.stderr,
        )
        return 2
    frontier = dict(previous.get("frontier", {}))  # kept when a dated file is absent
    for name, rel in FRONTIER_FILES:
        p = root / rel
        if private_reason(rel) or _is_link(str(p)):
            continue  # the guard: never opened
        last = last_date_of(p) if p.is_file() else None
        if last:
            frontier[name] = {"path": rel, "last_date": last}
    manifest = {
        "schema": SCHEMA,
        "generated": date.today().isoformat(),
        "root_used": str(root),
        "note": (
            "Every dataset the engine owns: path relative to the data root, byte size, sha256. "
            "The data root is the operator's desktop (SWE_DATA_ROOT); git holds no data (D31). "
            "Verify a root with: python scripts/data_manifest.py check --root <root>."
        ),
    }
    for key in ("git_sources", "drive"):  # ledger metadata survives a rebuild
        if key in previous:
            manifest[key] = previous[key]
    if frontier:
        manifest["frontier"] = frontier
    manifest["counts"] = _counts(files)
    manifest["files"] = files
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    print(_guard_line(left_out))
    print(f"wrote {out}: {len(files)} files, {sum(f['size'] for f in files) / 1e6:.1f} MB")
    for name, f in frontier.items():
        print(f"frontier {name}: {f['last_date']} ({f['path']})")
    return 0


def _counts(files: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for f in files:
        g = out.setdefault(f["group"], {"files": 0, "bytes": 0})
        g["files"] += 1
        g["bytes"] += f["size"]
    return dict(sorted(out.items()))


def _select(manifest: dict, group: str | None) -> list[dict]:
    files = manifest["files"]
    return [f for f in files if f.get("group") == group] if group else files


def cmd_check(args: argparse.Namespace) -> int:
    root = resolve_root(args.root)
    manifest = load_manifest(Path(args.manifest) if args.manifest else DEFAULT_MANIFEST)
    files = _select(manifest, args.group)
    missing, mismatched, ok = [], [], 0
    for f in files:
        p = root / f["path"]
        if not p.is_file():
            missing.append(f["path"])
            continue
        size = p.stat().st_size
        if size != f["size"]:
            mismatched.append(f"{f['path']} (size {size} != {f['size']})")
            continue
        if not args.size_only:
            digest = sha256_of(p)
            if digest != f["sha256"]:
                mismatched.append(f"{f['path']} (sha256 differs)")
                continue
        ok += 1
    print(f"root: {root}")
    print(
        f"checked {len(files)} manifest files{' in group ' + args.group if args.group else ''}: "
        f"{ok} ok, {len(missing)} missing, {len(mismatched)} mismatched"
        f"{' (size only)' if args.size_only else ''}"
    )
    for m in missing:
        print(f"  MISSING    {m}")
    for m in mismatched:
        print(f"  MISMATCH   {m}")
    if args.extra:
        known = {f["path"] for f in manifest["files"]}
        left_out: dict[str, int] = {}
        extra = [rel for rel, _ in iter_root_files(root, left_out) if rel not in known]
        print(f"extra data files under the root not in the manifest: {len(extra)}")
        for e in extra[: args.limit]:
            print(f"  EXTRA      {e}")
        print(_guard_line(left_out))
    return 1 if (missing or mismatched) else 0


def _load_previous(path: Path) -> dict:
    """The manifest already at ``path`` (for ledger carry-over), or ``{}``."""
    if not path.is_file():
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
    except (OSError, ValueError):
        return {}
    return m if isinstance(m, dict) and m.get("schema") == SCHEMA else {}


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=check, text=False
    )


def _git_has_object(repo: Path, spec: str) -> bool:
    return _git(repo, "cat-file", "-e", spec, check=False).returncode == 0


def _git_write_blob(repo: Path, spec: str, dest: Path) -> str:
    """Stream ``git cat-file blob <spec>`` into ``dest`` (via a temp file); return sha256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".materializing")
    h = hashlib.sha256()
    with open(tmp, "wb") as fh:
        proc = subprocess.Popen(
            ["git", "-C", str(repo), "cat-file", "blob", spec], stdout=subprocess.PIPE
        )
        assert proc.stdout is not None
        for block in iter(lambda: proc.stdout.read(1 << 20), b""):
            h.update(block)
            fh.write(block)
        if proc.wait() != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"git cat-file blob {spec} failed")
    os.replace(tmp, dest)
    return h.hexdigest()


def cmd_materialize(args: argparse.Namespace) -> int:
    """Create every manifest file missing from the root from the git objects named
    in ``git_sources`` and verify it. Existing files are never overwritten."""
    root = resolve_root(args.root)
    repo = Path(args.repo).resolve() if args.repo else REPO
    manifest = load_manifest(Path(args.manifest) if args.manifest else DEFAULT_MANIFEST)
    sources: dict[str, str] = manifest.get("git_sources") or {}
    files = _select(manifest, args.group)
    present, written, mismatched, unavailable, failed = 0, 0, [], [], []
    print(f"root: {root}\nrepo: {repo}")
    if not sources:
        print("manifest has no git_sources: nothing to materialize from git")
    needed = sorted({f.get("git_source") for f in files if f.get("git_source")} - set(sources))
    for src in needed:
        unavailable.append(f"{src}: not in the manifest's git_sources")
    for f in files:
        dest = root / f["path"]
        if dest.is_file():
            if dest.stat().st_size == f["size"] and (
                args.size_only or sha256_of(dest) == f["sha256"]
            ):
                present += 1
            else:
                mismatched.append(f["path"])
            continue
        src = f.get("git_source")
        commit = sources.get(src or "")
        if not commit:
            unavailable.append(f"{f['path']}: no git source")
            continue
        spec = f"{commit}:{f.get('git_path') or f['path']}"
        if not _git_has_object(repo, spec):
            branch = src.split(":", 1)[1] if src and ":" in src else src
            how = (
                "git fetch origin main (a shallow clone also needs --unshallow), or pass a"
                " repository restored from the full-history bundle as --repo"
                " (docs/DATA_POLICY.md, first fill)"
                if branch == "main"
                else "restore the full-history bundle into a repository of its own and pass it"
                " as --repo (docs/DATA_POLICY.md, first fill)"
            )
            unavailable.append(f"{f['path']}: object {commit[:9]} absent — {how}")
            continue
        if args.dry_run:
            print(f"  WOULD WRITE {f['path']} ({f['size']} bytes from {src})")
            written += 1
            continue
        try:
            digest = _git_write_blob(repo, spec, dest)
        except (OSError, RuntimeError) as exc:
            failed.append(f"{f['path']}: {exc}")
            continue
        if digest != f["sha256"] or dest.stat().st_size != f["size"]:
            dest.unlink(missing_ok=True)
            failed.append(f"{f['path']}: bytes from git do not match the manifest (removed)")
            continue
        written += 1
        print(f"  WROTE      {f['path']} ({f['size']} bytes from {src}, sha256 ok)")
    verb = "would write" if args.dry_run else "wrote"
    print(
        f"materialize {len(files)} manifest files: {present} already present, {verb} {written}, "
        f"{len(mismatched)} mismatched (kept, not overwritten), {len(unavailable)} unavailable, "
        f"{len(failed)} failed"
    )
    for m in mismatched:
        print(f"  MISMATCH   {m}")
    for u in unavailable:
        print(f"  UNAVAILABLE {u}")
    for x in failed:
        print(f"  FAILED     {x}")
    return 1 if (mismatched or unavailable or failed) else 0


def cmd_census(args: argparse.Namespace) -> int:
    root = resolve_root(args.root)
    manifest = load_manifest(Path(args.manifest) if args.manifest else DEFAULT_MANIFEST)
    by_group: dict[str, list[dict]] = {}
    for f in manifest["files"]:
        by_group.setdefault(f["group"], []).append(f)
    print(f"root: {root}")
    print(f"{'group':<12}{'manifest':>10}{'present':>10}{'size-ok':>10}{'MB':>10}")
    total_missing = 0
    for g, fs in sorted(by_group.items()):
        present = [f for f in fs if (root / f["path"]).is_file()]
        size_ok = [f for f in present if (root / f["path"]).stat().st_size == f["size"]]
        total_missing += len(fs) - len(present)
        print(
            f"{g:<12}{len(fs):>10}{len(present):>10}{len(size_ok):>10}{sum(f['size'] for f in fs) / 1e6:>10.1f}"
        )
    print(f"missing overall: {total_missing}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    commands = (
        ("build", cmd_build),
        ("check", cmd_check),
        ("census", cmd_census),
        ("materialize", cmd_materialize),
    )
    for name, fn in commands:
        sp = sub.add_parser(name)
        sp.add_argument("--root", help="data root (default: $SWE_DATA_ROOT or the repo root)")
        sp.add_argument("--manifest", help=f"manifest path (default: {DEFAULT_MANIFEST})")
        if name == "build":
            sp.add_argument(
                "--out", help="where to write the manifest (default: data/DATA_MANIFEST.json)"
            )
        if name in ("check", "materialize"):
            sp.add_argument(
                "--group",
                help="only this dataset group (deep, broad_pull, bloomberg, features, ticks, raw, processed, archive, data)",
            )
            sp.add_argument(
                "--size-only",
                action="store_true",
                help="treat an existing file with the right size as present (no hashing)",
            )
        if name == "materialize":
            sp.add_argument(
                "--repo", help="git repository holding the objects (default: this repository)"
            )
            sp.add_argument(
                "--dry-run", action="store_true", help="report what would be written; write nothing"
            )
        if name == "check":
            sp.add_argument(
                "--extra",
                action="store_true",
                help="also list data files under the root that the manifest does not know",
            )
            sp.add_argument("--limit", type=int, default=50, help="max extra files to print")
        sp.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
