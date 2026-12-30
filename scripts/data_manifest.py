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
also counts the data files in the listed folders that the manifest does not know
and names the first of them (``--limit``). Pure standard library; no network.

**The private-files guard** (D29's amendment of 2026-11-17; D31 as amended by
D40; D40 point 19). Account files and credentials stay out of the manifest. Two
locks, the first one first:

1. **The list.** ``build`` and ``check --extra`` look only into the folders and
   files ``LISTED`` names, those of today's rows, and at the rows the manifest
   already has. A new store is added to the list by name when it is built.
   Anything else in the root's four data folders (``WALK_DIRS``) is counted and
   not opened; only code, notes and logs (``SKIP_SUFFIXES``, ``SKIP_NAMES``) are
   passed over without a count. What lies beside the four is not looked at.
2. **The names.** Inside those folders ``private_reason`` refuses a path when
   any part of it has an account or a credential name it knows. Capitals, "-",
   "_", "." and spaces separate words, accents do not matter, and a copy, a
   backup or a packed file with a usual ending is judged by the name of its
   original. Digits separate words too, but not for the key words, "env" and
   the names of two words. The guard knows the usual forms, not every one:
   "auth2.txt", "NAVHistory.csv" and "server.pem.old" are refused; "key2.txt",
   "env2.txt", "api_key2.txt", "theta_key_2026.txt", "realized_pl2026.csv",
   "navhistory.csv" and "server.pem_old" are not.

When they look for files, ``build`` and ``check --extra`` follow no link and no
junction below the root; ``check``, ``census`` and ``materialize`` do, for the
rows the manifest has.

When they finish, ``build`` and ``--extra`` say how many paths were left out, by
reason, never their names; a folder counts as one. ``build`` refuses to write a
manifest, and every command to use one, that

- names a private path as a row, as a row's ``git_path`` or ``git_source``, as a name or a
  ``path`` in the frontier or as the name of a git source, or has an account id in a
  ``drive`` name;
- has an account id as a value in ``drive`` or in a field of the frontier;
- has a frontier date that is not exactly YYYY-MM-DD and a real date;
- has a git source that is not a commit id: 40 characters, 0-9 and a-f. (The account-id
  check is not used on these: about one commit id in seventeen looks like one by chance.)

It says which of these it found and how many, never what stands there. No command takes a
root in a folder named after an account store or an account id: a name that holds "ibkr",
"pm-private" or another of ``ACCOUNT_PHRASES``, that is "account" or "accounts", or whose
first word is "flex" ("flex_exports", but not "flexexports" or "flex2026").

``build`` keeps a row for every path of the list it writes over: ``--out``, by default
``data/DATA_MANIFEST.json``; it does not use ``--manifest``. With a new ``--out`` it starts
from nothing: the old list's rows, sources and ``drive`` are not carried over. When rows'
files are behind a link, left out or not in the root, it says how many, names the first 20
of these rows and writes nothing;
``--drop-absent`` drops the rows whose file is not in the root, on purpose, but none when
another row would be lost too. A manifest that is there but cannot be read (it does not
open, is not valid JSON, has a name twice in one object, has another schema, its "files" is
not a list of rows with a path, or its frontier, git sources or ``drive`` is not an object —
an empty value, 0, false or null counts as absent) also stops ``build``, and no option goes
around that: restore it, because without it the rows, sources and dates it held are lost.

What the guard cannot see: it knows the usual private names, not every one. A private
file it does not know ("bankholdings.csv", "stuff.csv") inside a listed folder becomes a
row; so does a hard link to a private file under an ordinary name. An account id is known
in its usual spellings, not in every one. For example, it may pass with a separator and
only six digits, with a colon, a slash or two spaces after its letter, with its digits in
groups, or with a separator and digits that make a date ("F_20260102"). That is why the
list comes first, and why a person reads the new rows before a manifest is committed. A data
file whose name only looks private is left out and counted. Price files of four tickers
are the exception, by their exact names (".csv", ".csv.gz" or ".parquet"): "KEY.csv" and
"KEYS.csv" pass in every listed folder, "IBKR.csv" and "FLEX.csv" only directly in the two
per-ticker stores (``TICKER_STORES``), where a date may stand before all four
("2025-11-22_KEY.csv"). A folder "ticker=KEY", "ticker=KEYS", "ticker=IBKR" or
"ticker=FLEX" passes. The guard does not authorize a ``build``: that still waits for the
Operator's word (``docs/DATA_POLICY.md`` §5).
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
from collections.abc import Iterable, Iterator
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
# The top folders of a data root.
WALK_DIRS: tuple[str, ...] = ("data", "data_raw", "data_processed", "data_archive")
# The folders and files ``build`` and ``check --extra`` look into: those of today's rows.
# "By a named list of paths, not the whole root" (D40 point 19): a new store is added here,
# by name, when it is built. ``data_archive/drive-legacy/`` stays out by that same point.
# A new file in a listed folder becomes a new row. Of the feature shards only the AAPL
# sample is listed: the others are made again from the data.
LISTED: tuple[str, ...] = (
    "data/bloomberg",
    "data/features/_lineage/lineage.parquet",
    "data/features/_registry/registry.json",
    "data/features/dynamics/ticker=AAPL",
    "data/features/events/ticker=AAPL",
    "data/features/labels/ticker=AAPL",
    "data/features/options_features/ticker=AAPL",
    "data/features/regime/ticker=AAPL",
    "data/features/technical/ticker=AAPL",
    "data/features/vol_edge/ticker=AAPL",
    "data/features/volatility/ticker=AAPL",
    "data_raw/bloomberg/ticks",
    "data_raw/ohlcv",
    "data_raw/yfinance/options",
    "data_raw/sp500_constituents_current.csv",
    "data_processed/trade_universe",
    "data_archive/backup-drive-tier-c-2026-07-22",
    "data_archive/claude-daybot-bloomberg-pull",
    "data_archive/data-drive-migration",
    "data_archive/deep-history-bloomberg-raw",
)
# Code and notes beside the data are not data files.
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

# The guard's names (see the module docstring). Every name below is written folded: small
# letters, no accents. A "word" is a run of letters and digits; a "run" is a word's letters
# between digits ("pnl2026q4" has "pnl" and "q").
CREDENTIAL_NAMES: tuple[str, ...] = (
    ".env",
    ".netrc",
    "_netrc",
    ".pgpass",
    ".pypirc",
    ".npmrc",
    ".git-credentials",
    ".boto",
    ".ssh",
    ".aws",
    ".azure",
    ".gnupg",
    ".kube",
    "rclone.conf",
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
# The SSH key names, with any suffix ("id_rsa.bak", "id_ed25519.pub").
CREDENTIAL_PREFIXES: tuple[str, ...] = ("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519")
# Anywhere in a word. "token" in the language-model sense ("tokenizer") is no credential.
CREDENTIAL_WORD = re.compile(
    "credential|secret|password|passwd|passphrase|token(?!i[sz])|apikey|privatekey|accesskey|dbpass"
)
# A whole run. "mykey" and "thetakey" are named one by one: a word that only ends in "key"
# may be a ticker ("WKEY") or an ordinary word ("turkey").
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
    "mykey",
    "mykeys",
    "thetakey",
    "thetakeys",
)
# Two words side by side.
CREDENTIAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("api", "key"),
    ("private", "key"),
    ("access", "key"),
    ("auth", "key"),
    ("db", "pass"),
)
# The last word, with or without the suffix ("key.json", "theta_key.txt", "my.keys"; not
# "key_dates.csv"), or a name of two words that begins with one ("env.backup").
KEY_WORDS: tuple[str, ...] = ("key", "keys", "keyfile")
CREDENTIAL_STEMS: tuple[str, ...] = (*KEY_WORDS, "env")
# KeyCorp, Keysight, Interactive Brokers and Flex are tickers too: the per-ticker stores name
# a folder "ticker=KEY" and a file "KEY.csv" or "2025-11-22_KEY.csv". A file "IBKR.csv" is a
# price file only in the stores named here; anywhere else it is an account word.
TICKER_NAMES = re.compile(r"ticker=(?:KEYS?|IBKR|FLEX)|KEYS?\.(?:csv|csv\.gz|parquet)")
TICKER_STORES: tuple[str, ...] = ("data_raw/ohlcv", "data_raw/yfinance/options")
TICKER_FILES = re.compile(r"(?:\d{4}-\d\d-\d\d_)?(?:KEYS?|IBKR|FLEX)\.(?:csv|csv\.gz|parquet)")
# A copy, a backup or a packed file is judged by the name of its original, as Windows
# Explorer and backup tools write them.
DECORATION = re.compile(
    r"(?:\.(?:bak|old|orig|backup|save|tmp|txt|gz|zip|7z|tar|tgz|bz2|xz|zst|rar)|~)+$"
    r"|\s*\(\d+\)"
    r"|\s+-\s+copy\b"
    r"|^copy\s+of\s+"
    r"|[-_]backup\b"
)
# Account files. The account fence is data_processed/ibkr/ (D40). Words that market or
# fundamentals data also uses ("trades", "orders", "statement", "balance", "margin",
# "holding", "transactions", "session") are not account words.
ACCOUNT_PREFIXES: tuple[str, ...] = ("ibkr", "flex")
ACCOUNT_WORDS: tuple[str, ...] = (
    "account",
    "accounts",
    "acct",
    "accts",
    "broker",
    "brokers",
    "tws",
    "ib",
    "ibgateway",
    "position",
    "positions",
    "mypositions",
    "holdings",
    "portfolio",
    "portfolios",
    "ledger",
    "ledgers",
    "balances",
    "statements",
    "nav",
    "fills",
    "executions",
)
# Inside a run: "pnl", which no English word holds ("DailyPnL", "realizedpnl").
ACCOUNT_RUN_PART = "pnl"
ACCOUNT_PAIRS: tuple[tuple[str, str], ...] = (
    ("p", "l"),
    ("realized", "pl"),
    ("unrealized", "pl"),
)
# Anywhere in a name, with the separators taken out ("Activity Statement", "pm-private").
ACCOUNT_PHRASES: tuple[str, ...] = (
    "pmprivate",
    "ibkr",
    "interactivebrokers",
    "brokerage",
    "accountbalance",
    "accountstatement",
    "accountsummary",
    "activitystatement",
    "openposition",
    "flexquery",
    "profitandloss",
    "profitloss",
    "portfolioanalyst",
    "netliquidation",
    "tradeconfirm",
    "dividendsreceived",
    "dividendreceived",
    "taxlot",
    "realizedgain",
    "costbasis",
    "washsale",
    "w8ben",
)
# US tax forms of an account: "1099-B", "1099b", "1099-DIV", "1099s", "1099 tax", or a 1099
# beside a year ("1099_2025"); "Form1099" counts as "1099". A bare "1099" is not refused.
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
# An IBKR account id is "U", "DU", "F" or "DF" and digits (individual, demo, advisor and
# demo-advisor accounts). Known are a whole word with 6 to 9 digits and, with 7 to 9 digits,
# one with a single separator after its letter or one grown onto a longer word. In the last
# two, eight digits that make a date are a date ("F_20260102", "etf20260102").
ACCOUNT_ID = re.compile(r"d?[uf]\d{6,9}")
ACCOUNT_ID_LOOSE = re.compile(r"(?:d?[uf]|(?<![a-z])d?[uf][-_. ])(\d{7,9})(?!\d)")
DATE_DIGITS = re.compile(r"(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])")
# The parts of a manifest that carry values, each an object or absent.
VALUE_PARTS: tuple[str, ...] = ("frontier", "git_sources", "drive")
# The shapes of those values. date.fromisoformat alone also reads "20260102" and
# "2026-W01-1", so the shape is checked first.
ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
COMMIT_ID = re.compile(r"[0-9a-f]{40}")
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
    """A name in small letters, as Windows compares it, without accents and with
    compatibility forms such as full-width letters made plain."""
    folded = unicodedata.normalize("NFKC", name).upper().casefold()
    return "".join(c for c in unicodedata.normalize("NFKD", folded) if not unicodedata.combining(c))


def _split_at_capitals(name: str) -> str:
    """ "MyIBKRData" as "My IBKR Data": words that only their capitals keep apart."""
    plain = unicodedata.normalize("NFKC", name)
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", plain)


def _words(name: str) -> list[str]:
    """The words of a folded name: "-", "_", "." and spaces separate alike."""
    return [w for w in re.split(r"[^0-9a-z]+", name) if w]


def _pairs(words: list[str]) -> list[tuple[str, str]]:
    return list(zip(words, words[1:], strict=False))


def _is_credential(name: str, base: str) -> bool:
    """``name`` is a folded name, ``base`` the same without what a copy or a pack adds."""
    words, base_words = _words(name), _words(base)
    runs = [r for w in words for r in re.findall(r"[a-z]+", w)]
    stem_words = _words(re.sub(r"(?<=.)\.[^.]*$", "", base))
    return (
        any(n in CREDENTIAL_NAMES or n.startswith(".env.") for n in (name, base))
        or any(n.endswith((".env", *CREDENTIAL_SUFFIXES)) for n in (name, base))
        or base.startswith(CREDENTIAL_PREFIXES)
        or (0 < len(base_words) <= 2 and base_words[0] in CREDENTIAL_STEMS)
        or any(ws[-1] in KEY_WORDS for ws in (base_words, stem_words) if ws)
        or any(CREDENTIAL_WORD.search(w) for w in words)
        or any(r in CREDENTIAL_SHORT_WORDS for r in runs)
        or any(pair in CREDENTIAL_PAIRS for pair in _pairs(words))
    )


def _is_tax_form(words: list[str]) -> bool:
    words = [re.sub(r"^form(?=1099)", "", w) for w in words]
    return any(
        w.removeprefix("1099") in TAX_FORM_KINDS for w in words if w.startswith("1099")
    ) or any(
        (a == "1099" and (b in TAX_FORM_KINDS or TAX_YEAR.fullmatch(b)))
        or (b == "1099" and TAX_YEAR.fullmatch(a))
        for a, b in _pairs(words)
    )


def _has_account_id(name: str) -> bool:
    return any(ACCOUNT_ID.fullmatch(w) for w in _words(name)) or any(
        not DATE_DIGITS.fullmatch(d) for d in ACCOUNT_ID_LOOSE.findall(name)
    )


def _is_account(name: str, base: str) -> bool:
    words = _words(name)
    runs = [r for w in words for r in re.findall(r"[a-z]+", w)]
    joined = ("".join(words), "".join(_words(base)))
    return (
        any(phrase in j for j in joined for phrase in ACCOUNT_PHRASES)
        or any(r.startswith(ACCOUNT_PREFIXES) or r in ACCOUNT_WORDS for r in runs)
        or any(ACCOUNT_RUN_PART in r for r in runs)
        or any(pair in ACCOUNT_PAIRS for pair in _pairs(words))
        or _is_tax_form(words)
        or _has_account_id(name)
    )


def _part_reason(part: str) -> str | None:
    """The reason ("credential" or "account") one folder or file name is private, or None."""
    if TICKER_NAMES.fullmatch(part):
        return None
    spellings = []
    for text in (part, _split_at_capitals(part)):
        name = _fold(text).rstrip(" .")
        spellings.append((name, DECORATION.sub("", name).rstrip(" .")))
    if any(_is_credential(name, base) for name, base in spellings):
        return "credential"
    if any(_is_account(name, base) for name, base in spellings):
        return "account"
    return None


def private_reason(rel: str) -> str | None:
    """Why a path relative to the root must stay out of the manifest, or None.

    Every part is checked, the folders and the file alike, and "/" and "\\"
    separate parts alike: one private part makes the whole path private.
    """
    parts = [part for part in re.split(r"[\\/]+", rel) if part]
    if "/".join(parts[:-1]) in TICKER_STORES and TICKER_FILES.fullmatch(parts[-1]):
        return None
    for part in parts:
        reason = _part_reason(part)
        if reason:
            return reason
    return None


def _is_link(path: str) -> bool:
    """A symbolic link, or on Windows a junction (as scripts/drive_consolidate.py's
    _is_link): the search for files follows none. os.path.isjunction is Python 3.12's;
    on 3.11 a junction is known by its reparse tag, which os.lstat reports on Windows."""
    if os.path.islink(path):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        return bool(isjunction(path))
    try:
        return getattr(os.lstat(path), "st_reparse_tag", 0) == JUNCTION_TAG
    except OSError:
        return False


def _through_link(root: Path, rel: str) -> bool:
    """A path under the root is a link, or a folder on the way to it is one."""
    at = root
    for part in rel.split("/"):
        at = at / part
        if _is_link(str(at)):
            return True
    return False


def _is_real_date(value: object) -> bool:
    if not (isinstance(value, str) and ISO_DATE.fullmatch(value)):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _texts(value: object) -> Iterator[str]:
    """Every text in a JSON value, at any depth, the names in its objects among them."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for name, inner in value.items():
            yield name
            yield from _texts(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _texts(inner)


def _faults(manifest: dict) -> str:
    """What bars a manifest from being written or used, by kind and number, or "". What
    stands there is never repeated.

    The names under ``drive`` are those of Drive folders, the fence's among them: there only
    an account id counts. The account-id check is not used on the git sources, because it
    takes about one ordinary commit id in seventeen for an account id."""
    frontier, sources, drive = (manifest.get(part) or {} for part in VALUE_PARTS)
    dated = [f if isinstance(f, dict) else {"": f} for f in frontier.values()]
    named = [f.get(key) for f in manifest["files"] for key in ("path", "git_path", "git_source")]
    named += [*frontier, *(f.get("path") for f in dated), *sources]
    values = [*drive.values(), *({**f, "path": None} for f in dated)]  # the path is above
    found = (
        (
            sum(1 for rel in named if rel and private_reason(str(rel)))
            + sum(1 for name in drive if _has_account_id(_fold(name))),
            "private path(s)",
        ),
        (
            sum(1 for text in _texts(values) if _has_account_id(_fold(text))),
            "account id(s) as a value",
        ),
        (
            sum(1 for f in dated if not _is_real_date(f.get("last_date"))),
            "frontier date(s) that are not a real YYYY-MM-DD",
        ),
        (
            sum(1 for c in sources.values() if not (isinstance(c, str) and COMMIT_ID.fullmatch(c))),
            "git source(s) that are not a 40-character commit id",
        ),
    )
    return ", ".join(f"{n} {kind}" for n, kind in found if n)


def _each_name_once(pairs: list[tuple[str, object]]) -> dict:
    """A JSON object, refused when a name stands in it twice: Python's reader would keep the
    last value and drop the first, which nobody would then check or miss."""
    names = dict(pairs)
    if len(names) < len(pairs):
        raise ValueError("a name twice in one object")
    return names


def _read_manifest(path: Path) -> tuple[dict, str]:
    """The manifest at ``path`` and "", or ``{}`` and what is wrong with it. What stands in
    the file is never repeated."""
    try:
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh, object_pairs_hook=_each_name_once)
    except OSError:
        return {}, "cannot be opened"
    except (ValueError, RecursionError):
        return {}, "is not valid JSON in UTF-8, or has a name twice in one object"
    if not isinstance(m, dict):
        return {}, "is not a JSON object"
    if m.get("schema") != SCHEMA:
        return {}, f"does not have schema {SCHEMA}"
    rows = m.get("files")
    if not isinstance(rows, list) or not all(
        isinstance(r, dict) and isinstance(r.get("path"), str) and r["path"] for r in rows
    ):
        return {}, 'has no "files" list of rows with a path'
    if len({r["path"] for r in rows}) < len(rows):  # a rebuild would keep one and lose the rest
        return {}, "lists a file twice"
    for part in VALUE_PARTS:
        if not isinstance(m.get(part) or {}, dict):
            return {}, f'has a "{part}" that is not an object'
    return m, ""


def load_manifest(path: Path) -> dict:
    m, wrong = _read_manifest(path)
    if wrong:
        raise SystemExit(f"manifest {path} {wrong}")
    faults = _faults(m)
    if faults:
        raise SystemExit(
            f"manifest {path} carries {faults} (not shown): correct it before using it "
            "(the guard, D40 point 19)"
        )
    return m


def _is_account_folder(part: str) -> bool:
    """A folder on the way to a root that is named after an account store. Narrower than the
    names inside a root: "fills" or "ledger" may be anybody's folder."""
    name = _fold(part)
    words = _words(_fold(_split_at_capitals(part)))
    return (
        any(phrase in "".join(_words(name)) for phrase in ACCOUNT_PHRASES)
        or words[:1] == ["flex"]
        or words in (["account"], ["accounts"])
        or _has_account_id(name)
    )


def resolve_root(arg: str | None) -> Path:
    raw = arg or os.environ.get("SWE_DATA_ROOT", "").strip()
    root = (Path(raw).expanduser() if raw else REPO).resolve()  # a link or junction to its target
    if any(_is_account_folder(part) for part in root.parts):
        raise SystemExit(
            "the root is, or lies in, a private folder (name not shown): refused "
            "(the guard, D40 point 19)"
        )
    return root


def _is_listed(rel: str, folder: bool, also: Iterable[str] = ()) -> bool:
    """In ``LISTED`` (or ``also``) or below it, or for a folder also on the way to it."""
    rel = rel.casefold()
    return any(
        rel == p or rel.startswith(p + "/") or (folder and p.startswith(rel + "/"))
        for p in (p.casefold() for p in (*LISTED, *also))
    )


def iter_root_files(root: Path, left_out: dict[str, int] | None = None, rows: Iterable[str] = ()):
    """Yield (path relative to the root, path) for each data file ``LISTED`` covers, or that
    is one of ``rows``: the paths a manifest already carries, so that a rebuild keeps them.

    A folder that is not on the list, is private or is a link is never entered, and a
    file that is any of these is never yielded. Each one is counted in ``left_out`` by
    reason ("not listed", "credential", "account", "link"); its name is never recorded.
    """
    counts = left_out if left_out is not None else {}

    def refused(path: str, rel: str, folder: bool) -> bool:
        reason = (
            (None if _is_listed(rel, folder, rows) else "not listed")
            or private_reason(rel)
            or ("link" if _is_link(path) else None)
        )
        if reason:
            counts[reason] = counts.get(reason, 0) + 1
        return reason is not None

    for top in WALK_DIRS:
        base = root / top
        if not base.is_dir() or refused(str(base), top, folder=True):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            rel_dir = Path(dirpath).relative_to(root).as_posix()
            dirnames[:] = [
                d
                for d in dirnames
                if d not in SKIP_NAMES
                and not refused(os.path.join(dirpath, d), f"{rel_dir}/{d}", folder=True)
            ]
            for fn in sorted(filenames):
                if fn in SKIP_NAMES or fn.endswith(SKIP_SUFFIXES):
                    continue
                if refused(os.path.join(dirpath, fn), f"{rel_dir}/{fn}", folder=False):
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
    previous, wrong = ({"files": []}, "") if _is_absent(out) else _read_manifest(out)
    if wrong:
        print(
            f"build refused: {out} is there but {wrong}, so it is left as it was. Restore it from "
            "its last good version (the committed one: git restore --source=HEAD data/DATA_MANIFEST.json); "
            "do not delete it: the rows, sources and dates it held would be lost",
            file=sys.stderr,
        )
        return 2
    faults = _faults(previous)
    if faults:
        print(
            f"build refused: {out} already carries {faults} (not shown); correct it first",
            file=sys.stderr,
        )
        return 2
    prev_files = {f["path"]: f for f in previous["files"]}
    files = []
    left_out: dict[str, int] = {}
    for rel, p in iter_root_files(root, left_out, prev_files):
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
    lost = sorted(set(prev_files) - {f["path"] for f in files})
    absent = {r for r in lost if not (root / r).exists() and not _through_link(root, r)}
    if lost and not (args.drop_absent and absent == set(lost)):
        print(
            f"build refused: {len(lost)} row(s) of {out} would be lost, so it is left as it was. "
            "Bring the files back, or, for files that are gone on purpose, pass --drop-absent:",
            file=sys.stderr,
        )
        for rel in lost[:20]:
            why = "not in the root" if rel in absent else "there, but behind a link or left out"
            print(f"  LOST       {rel} ({why})", file=sys.stderr)
        return 2
    dated = previous.get("frontier") or {}
    # a date goes with the file it was read from
    frontier = {name: f for name, f in dated.items() if f.get("path") not in lost}
    for name, rel in FRONTIER_FILES:
        p = root / rel
        if private_reason(rel) or _through_link(root, rel):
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
    faults = _faults(manifest)
    if faults:  # the walker let a private path in, or a data file has a wrong date
        print(
            f"build refused: the new list would carry {faults} (not shown); nothing is written",
            file=sys.stderr,
        )
        return 2
    text = json.dumps(manifest, indent=1) + "\n"  # whole before the old list is opened
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(_guard_line(left_out))
    if lost:
        print(f"dropped {len(lost)} row(s) whose file is not in the root (--drop-absent)")
    undated = set(dated) - set(frontier)
    if undated:
        print(f"dropped {len(undated)} frontier date(s) with them")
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
        extra = [rel for rel, _ in iter_root_files(root, left_out, known) if rel not in known]
        print(f"extra data files in the listed folders, not in the manifest: {len(extra)}")
        for e in extra[: args.limit]:
            print(f"  EXTRA      {e}")
        print(_guard_line(left_out))
    return 1 if (missing or mismatched) else 0


def _is_absent(path: Path) -> bool:
    """Nothing stands at ``path``, not even a link to nowhere. Where this user may not look,
    something may stand: that is not "absent"."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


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
            sp.add_argument(
                "--drop-absent",
                action="store_true",
                help="drop the rows whose file is not in the root, if no other row would be lost "
                "(default: refuse)",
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
                help="also list data files in the listed folders that the manifest does not know",
            )
            sp.add_argument("--limit", type=int, default=50, help="max extra files to print")
        sp.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
