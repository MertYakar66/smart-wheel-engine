"""scripts/drive_consolidate.py — the D33 Drive consolidation, against a fake Drive.

Pins:
- the census lists every object by parent id, verifies each area root, never
  follows a shortcut, recovers when Drive answers a query over several parents
  with nothing, and stops when its totals or ids differ from rclone's own listing
  (``lsjson``, one folder per query);
- the plan classifies each case:
  - redundant only when size, MD5 and SHA-256 all equal a root file (an empty file
    only when an empty file sits at its destination);
  - copy, with a collision-safe destination: same path with other bytes, a case
    clash, a duplicate name, a Windows-unsafe, reserved or rclone-rewritten name;
  - duplicate (a second Drive copy of the same bytes);
  - needs-byte-check (a missing hash never matches);
  - unresolved: a shortcut, a Google-format file, a credential name on any of an
    object's paths (``.git/config`` and ``rclone.conf`` included);
- a second round after copying plans nothing new;
- a read-only area is never deletable, and a Drive id is deletable only if every row
  naming it is;
- the inventory never reads a credential-shaped file;
- bytecheck settles by download, in a folder outside the root;
- copy:
  - refuses while byte checks are pending;
  - never overwrites: other bytes at a destination stop the run before anything is
    copied, and a file that appears mid-run is never replaced;
  - publishes only re-hashed downloads;
  - survives one undownloadable object;
  - resumes after an interruption without copying a file twice;
  - runs batches in parallel;
  - handles long paths;
- a copy that fails part-way leaves no partial file;
- verify re-hashes every copy and every root file a Drive object matched, refuses
  another root, and fails while byte checks are pending;
- a link or junction in the root is never a home for Drive bytes: the inventory does
  not follow it, the plan places nothing at or under it, and copy, sweep and verify
  refuse it;
- sweep copies a local folder's missing bytes, and only those, through the staging
  folder: a bad copy never reaches the root, a file that appears mid-run is never
  replaced, and a stale inventory is re-checked;
- an area name may hold one ``key=value`` part in each folder name (``ticker=AAPL``), and
  nothing else; a ticker folder can be planned as its own area (its plan can differ from a
  plan of the whole tree: see the end-to-end test);
- review 2 (#534): deletable only for bytes already in the root; a later row of the
  same object mirrors the first and is downloaded once; a folder with a second parent
  is never cleaned by path; a file without an MD5 is listed, not fatal; the census
  check lists one folder at a time; a git folder's config stays on Drive; no hash of a
  credential is kept; a destination never looks credential-shaped; ``_logs`` in any
  case; bytecheck carries on past one object and hands rclone absolute paths; a hard
  link falls back only where the volume cannot hold one; a staging name that cannot be
  removed is noted; a staging folder linked into the root is refused; sweep names what
  it passes over and stops on an unsafe name or an unreadable folder; a read-only
  source makes no read-only copy; an unexpected failure never exits 1;
- outputs never land inside the root;
- SHA256SUMS excludes the logs, credential names and itself; no output (SHA256SUMS, the
  plan, the ledger, the census, the copy log) is ever written through a link;
- the rclone filter agrees with the tool's own exclusion rule (when rclone is
  installed).

The fake rclone is a Python script run with this interpreter. It omits a zero
``size`` and stops a ``copyid`` at its first failing pair, as rclone does. Fixture
files are written as bytes, so the tests behave the same on Windows. No git is
needed.
"""

from __future__ import annotations

import csv
import errno
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "drive_consolidate", _REPO / "scripts" / "drive_consolidate.py"
)
dc = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(dc)

# Every invocation the fake rclone receives, in any test of this session, is recorded here,
# one new file per call, so calls made in parallel lose none (an append is not atomic on
# Windows). The folder is written into each copy of the fake. A session fixture checks the
# calls against the allowlist: the only verbs the tool may give rclone (D33: nothing that
# writes to Drive).
VERB_DIR = Path(tempfile.gettempdir()) / f"swe-fake-rclone-calls-{os.getpid()}"
ALLOWED_VERBS = frozenset({"version", "backend query", "lsjson", "backend copyid"})
_CHECKS_OPEN = [0]  # session fixtures still open: the last one to close removes VERB_DIR


def fake_calls() -> list[list[str]]:
    """Every invocation the fake rclone has recorded in this session so far, in order."""
    if not VERB_DIR.is_dir():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(VERB_DIR.iterdir())]


def verb_of(call: list[str]) -> str:
    if not call:
        return ""
    return " ".join(call[:2]) if call[0] == "backend" else call[0]


class _NoRealRclone(list):
    """What dc.RCLONE is outside the fake: any use of it fails the test that made it."""

    def __init__(self):
        super().__init__(["rclone"])
        self.used = False

    def __iter__(self):
        self.used = True
        raise AssertionError("dc.RCLONE used outside the fake rclone")


@pytest.fixture(autouse=True)
def no_rclone_outside_the_fake(monkeypatch):
    """Every test starts with dc.RCLONE a sentinel: only the fake, set by the test, may run."""
    sentinel = _NoRealRclone()
    monkeypatch.setattr(dc, "RCLONE", sentinel)
    yield sentinel
    assert not sentinel.used, "a test reached rclone outside the fake"


@pytest.fixture(scope="session", autouse=True)
def every_fake_rclone_call_is_allowed():
    """At the end of the session: every verb the fake received was an allowed one."""
    _CHECKS_OPEN[0] += 1
    start = len(fake_calls())
    yield
    bad = [c for c in fake_calls()[start:] if verb_of(c) not in ALLOWED_VERBS]
    _CHECKS_OPEN[0] -= 1
    if _CHECKS_OPEN[0] == 0:
        shutil.rmtree(VERB_DIR, ignore_errors=True)  # this session's own record of calls
    assert not bad, f"rclone given a verb outside the allowlist: {bad[:5]}"


FAKE_RCLONE = r"""
import hashlib, json, os, re, sys, time
args = sys.argv[1:]
os.makedirs(VERB_DIR, exist_ok=True)  # every invocation, one new file each: the session's check
_mine = f"{time.time_ns():020d}-{os.getpid()}-{os.urandom(4).hex()}.json"
with open(os.path.join(VERB_DIR, _mine), "x", encoding="utf-8") as fh:
    fh.write(json.dumps(args))
state = json.load(open(os.environ["FAKE_DRIVE"], encoding="utf-8"))
objs = state["objects"]
by_id = {o["id"]: o for o in objs}

def trashed(o, seen=()):
    # Drive reads an item as trashed when it, or a folder above it, is in the trash.
    if o.get("trashed"):
        return True
    for p in o.get("parents", []):
        up = by_id.get(p)
        if up is not None and p not in seen and trashed(up, (*seen, p)):
            return True
    return False

def edit_in_place(oid):
    new = bytes.fromhex(state["content"][oid]) + b"edited on Drive\n"
    for o in objs:
        if o["id"] == oid:
            o["size"] = str(len(new))
            o["md5Checksum"] = hashlib.md5(new).hexdigest()
            if "sha256Checksum" in o:
                o["sha256Checksum"] = hashlib.sha256(new).hexdigest()
    state["content"][oid] = new.hex()
    with open(os.environ["FAKE_DRIVE"], "w", encoding="utf-8") as fh:
        json.dump(state, fh)

def wire(o, flags=()):
    o = dict(o)
    if o.get("size") == "0":
        del o["size"]  # rclone's JSON omits a zero size (size,omitempty)
    # Drive returns owners only when asked: --drive-auth-owner-only, or -M (metadataFields).
    if "--drive-auth-owner-only" not in flags and "-M" not in flags:
        o.pop("owners", None)
    if "-M" not in flags:  # permissions come only with -M (metadataFields)
        o.pop("permissions", None)
    if trashed(o):
        o["trashed"] = True  # also when only a folder above it is trashed
    else:
        o.pop("trashed", None)  # omitempty
    return o

def mine(o):
    return any(u.get("me") for u in o.get("owners", []))

if os.environ.get("FAKE_CALLS"):
    with open(os.environ["FAKE_CALLS"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(args) + "\n")
if args[:1] == ["version"]:
    print("rclone v1.68.2")
    sys.exit(0)
if args[:2] == ["backend", "query"]:
    flags = {a for a in args[2:] if a.startswith("-")}
    q = [a for a in args[2:] if not a.startswith("-")][1]
    parents = set(re.findall(r"'([^']+)' in parents", q))
    if "root" in parents and state.get("root_id"):
        parents.add(state["root_id"])  # Drive's alias for My Drive's root
    name = re.search(r"name = '([^']*)'", q)
    live = "trashed = false" in q
    if os.environ.get("FAKE_MULTI_EMPTY") and len(parents - {"root"}) > 1:
        print("null")  # Google issue 149522397
        sys.exit(0)
    # Drive's name = '...' ignores case.
    out = [wire(o, flags) for o in objs if parents & set(o.get("parents", []))
           and (name is None or o["name"].casefold() == name.group(1).casefold())
           and not (live and trashed(o))]
    drop = set(filter(None, os.environ.get("FAKE_DROP_IN_OR", "").split(",")))
    if drop and len(parents - {"root"}) > 1:  # a short, not empty, answer to an OR of parents
        out = [o for o in out if o["id"] not in drop]
    if os.environ.get("FAKE_INCOMPLETE"):
        sys.stderr.write("ERROR : search result INCOMPLETE\n")
    print(json.dumps(out or None))
    sys.exit(0)
if args[:1] == ["lsjson"]:
    # rclone lsjson -R as rclone v1.74.4 lists Drive: folder by folder, by path.
    if "--disable" not in args or args[args.index("--disable") + 1] != "ListR" or "-R" not in args:
        sys.stderr.write("fake: the check must list one folder at a time (--disable ListR, -R)\n")
        sys.exit(3)
    if "--drive-auth-owner-only" in args:  # rclone's listing drops what the account does not own
        objs = [o for o in objs if o["mimeType"].endswith(".folder") or mine(o)]
    objs = [o for o in objs if not trashed(o)]
    top = args[args.index("--drive-root-folder-id") + 1]
    hashes = "--hash" in args or "--hash-type" in args
    all_gdocs = "--drive-show-all-gdocs" in args
    exportable = {"document", "spreadsheet", "presentation", "drawing"}
    # rclone's walk goes by path: one job per folder entry, keyed by its path, and each job
    # lists the folder its directory cache holds for that path, the last one listed under
    # that name (lib/dircache Put overwrites). So of two same-name sibling folders, one is
    # listed twice and the other's contents never. A folder reached by a second, different
    # path is listed again only with FAKE_SIZE_BY_PATH (rclone always does; the tests of what
    # a plan does with such a folder keep it off).
    by_path = os.environ.get("FAKE_SIZE_BY_PATH")
    folder_mime = "application/vnd.google-apps.folder"
    cache, jobs, first_path, out = {"": top}, [""], {}, []
    while jobs:
        path = jobs.pop(0)
        fid = cache[path]
        if (first_path.setdefault(fid, path) != path and not by_path) or path.count("/") > 60:
            continue
        for o in objs:
            if fid not in o.get("parents", []) or o["id"] == top:
                continue
            mt = o["mimeType"]
            if mt == "application/vnd.google-apps.shortcut" and "--drive-skip-shortcuts" in args:
                continue  # left out, never followed
            md5 = o.get("md5Checksum")
            google = mt.startswith("application/vnd.google-apps.") and mt != "application/vnd.google-apps.shortcut"
            if mt != folder_mime and not md5:
                # rclone shows a file without an MD5 only as a document: all of them with
                # --drive-show-all-gdocs, else only the Google types it can export
                if not all_gdocs and not (google and mt.rsplit(".", 1)[-1] in exportable):
                    continue
            if o["name"] == "":
                # path.Join(dir, "") is dir itself (drive.go:2012): a folder is put in the
                # cache under it, then filterDir drops the entry with an ERROR line and
                # carries on, exit 0 (fs/list/list.go:139-144); its subtree is never listed.
                if mt == folder_mime:
                    cache[path] = o["id"]
                why = "same as directory" if path == "" else "too short"
                obj = f"{path}: " if path else ""
                sys.stderr.write(
                    f"2026/10/15 00:00:00 ERROR : {obj}Entry doesn't belong in directory "
                    f'"{path}" ({why}) - ignoring\n'
                )
                continue
            here = f"{path}/{o['name']}" if path else o["name"]
            e = {"Path": here, "Name": o["name"], "MimeType": mt, "ID": o["id"],
                 "IsDir": mt == folder_mime, "Size": int(o.get("size", "0")) if md5 else -1}
            if hashes and md5:
                e["Hashes"] = {"md5": md5}
            out.append(e)
            if mt == folder_mime:
                cache[here] = o["id"]
                jobs.append(here)
    if os.environ.get("FAKE_LSJSON_INCOMPLETE"):
        sys.stderr.write("ERROR : search result INCOMPLETE")
    extra = int(os.environ.get("FAKE_SIZE_OFFSET", "0"))
    first = next((e for e in out if e.get("Hashes")), None)
    if extra and first:  # the same file listed again, under another path
        out.extend(dict(first) for _ in range(extra))
    print(json.dumps(out))
    sys.exit(0)
if args[:2] == ["backend", "copyid"]:
    pairs = args[3:]
    budget = os.environ.get("FAKE_BUDGET")
    fail = set(filter(None, os.environ.get("FAKE_FAIL_IDS", "").split(",")))
    for i in range(0, len(pairs), 2):
        oid, dest = pairs[i], pairs[i + 1]
        if not os.path.isabs(dest):
            sys.stderr.write(f"fake: {dest!r} is not absolute; rclone may read it as a remote\n")
            sys.exit(2)
        nomd5 = any(o["id"] == oid and not o.get("md5Checksum") for o in objs)
        if oid in fail or nomd5:
            sys.stderr.write(f'ERROR : failed copying "{oid}" to "{dest}": cannotDownloadAbusiveFile\n')
            sys.exit(1)
        if budget:
            left = int(open(budget).read())
            if left <= 0:
                sys.stderr.write("ERROR : simulated interruption\n")
                sys.exit(1)
            open(budget, "w").write(str(left - 1))
        edit = os.environ.get("FAKE_EDIT_ON_FETCH", "")
        if edit == oid + "|before":  # edited just before its download: new bytes arrive
            edit_in_place(oid)
        data = bytes.fromhex(state["content"][oid])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as fh:
            fh.write(data)
        with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as fh:
            fh.write(oid + "\n")
        if edit == oid + "|after":  # edited just after: the plan's bytes arrived
            edit_in_place(oid)
        rename = os.environ.get("FAKE_RENAME_AFTER_FETCH", "")
        if rename.startswith(oid + "|"):  # changed on Drive while the tool runs
            for o in objs:
                if o["id"] == oid:
                    o["name"] = rename.split("|", 1)[1]
            with open(os.environ["FAKE_DRIVE"], "w", encoding="utf-8") as fh:
                json.dump(state, fh)
        squat_link = os.environ.get("FAKE_SQUAT_LINK")
        if squat_link:
            link, target = squat_link.split("|")
            if not os.path.lexists(link):
                os.makedirs(os.path.dirname(link), exist_ok=True)
                try:
                    os.symlink(target, link, target_is_directory=True)
                except OSError:  # Windows without the symlink privilege: a junction, as the
                    if os.name != "nt":  # tests' own probe makes
                        raise
                    import _winapi
                    _winapi.CreateJunction(target, link)
        squat = os.environ.get("FAKE_SQUAT")
        if squat and not os.path.exists(squat):
            os.makedirs(os.path.dirname(squat), exist_ok=True)
            with open(squat, "wb") as fh:
                fh.write(b"appeared mid-run\n")
    sys.exit(0)
sys.exit(2)
"""


# My Drive's root as Drive names it: the API never returns the alias "root" as a parent.
MY_DRIVE_ROOT = "0AFakeMyDriveRootFolderUk9PVA"
OWNER = [{"kind": "drive#user", "me": True, "displayName": "The Owner"}]
SOMEONE_ELSE = [{"kind": "drive#user", "displayName": "Someone Else"}]
# The permissions Drive lists for an owner's own object; the census keeps no name or email.
OWNER_ONLY_PERMS = [
    {
        "kind": "drive#permission",
        "id": "perm-owner",
        "type": "user",
        "role": "owner",
        "emailAddress": "owner@example.invalid",
        "displayName": "The Owner",
    }
]


class FakeDrive:
    """A fake Drive. It always holds D36's chain, My Drive › The_Works › Projects ›
    OptionsEngine_Project (the pinned id), and swe-data/ in it (the pinned id): the
    ``census`` command reads both every time."""

    def __init__(self) -> None:
        self.objects: list[dict] = []
        self.content: dict[str, str] = {}
        self.n = 0
        self.folder("The_Works", MY_DRIVE_ROOT, "chain-the-works")
        self.folder("Projects", "chain-the-works", "chain-projects")
        self.folder("OptionsEngine_Project", "chain-projects", dc.PROJECT_FOLDER_ID)
        self.folder("swe-data", dc.PROJECT_FOLDER_ID, dc.SWE_DATA["id"])

    def _id(self) -> str:
        self.n += 1
        return f"id{self.n:04d}"

    def obj(self, oid: str) -> dict:
        return next(o for o in self.objects if o["id"] == oid)

    def folder(
        self, name: str, parent: str, oid: str | None = None, parents=None, owned=True
    ) -> str:
        oid = oid or self._id()
        self.objects.append(
            {
                "id": oid,
                "name": name,
                "mimeType": dc.FOLDER,
                "parents": parents or [parent],
                "modifiedTime": "2026-07-03T00:00:00Z",
                "owners": OWNER if owned else SOMEONE_ELSE,
                "permissions": OWNER_ONLY_PERMS,
            }
        )
        return oid

    def file(
        self,
        name,
        parent,
        data: bytes,
        *,
        sha=True,
        md5=None,
        sha256=None,
        parents=None,
        oid=None,
        owned=True,
    ):
        oid = oid or self._id()
        obj = {
            "id": oid,
            "name": name,
            "mimeType": "text/csv",
            "parents": parents or [parent],
            "size": str(len(data)),
            "md5Checksum": md5 or hashlib.md5(data).hexdigest(),
            "createdTime": "2026-07-01T00:00:00Z",
            "modifiedTime": "2026-07-02T00:00:00Z",
            "owners": OWNER if owned else SOMEONE_ELSE,
            "permissions": OWNER_ONLY_PERMS,
        }
        if md5 == "":
            del obj["md5Checksum"]  # Drive lists no MD5 for it
        if sha:
            obj["sha256Checksum"] = sha256 or hashlib.sha256(data).hexdigest()
        self.objects.append(obj)
        self.content[oid] = data.hex()
        return oid

    def special(self, name, parent, mime, **extra) -> str:
        oid = self._id()
        self.objects.append(
            {
                "id": oid,
                "name": name,
                "mimeType": mime,
                "parents": [parent],
                "owners": OWNER,
                "permissions": OWNER_ONLY_PERMS,
                **extra,
            }
        )
        return oid

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {"objects": self.objects, "content": self.content, "root_id": MY_DRIVE_ROOT}
            ),
            encoding="utf-8",
        )


def _env(tmp_path, monkeypatch, drive: FakeDrive, areas: list[dict], files: dict[str, bytes]):
    """Write the root, the fake Drive and the areas; point the tool at the fake rclone."""
    monkeypatch.setattr(dc, "RETRY_SLEEP", 0.0)
    monkeypatch.delenv("SWE_DATA_ROOT", raising=False)
    root = tmp_path / "root"
    root.mkdir()
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    state = tmp_path / "drive.json"
    drive.save(state)
    script = tmp_path / "fake_rclone.py"
    script.write_bytes((f"VERB_DIR = {str(VERB_DIR)!r}\n" + FAKE_RCLONE).encode())
    log = tmp_path / "copyid.log"
    log.write_bytes(b"")
    monkeypatch.setenv("FAKE_DRIVE", str(state))
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setattr(dc, "RCLONE", [sys.executable, str(script)])
    areas_path = tmp_path / "areas.json"
    areas_path.write_text(json.dumps(areas), encoding="utf-8")
    return {"tmp": tmp_path, "root": root, "areas": areas_path, "log": log, "drive": drive}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A root and a fake Drive with three areas, holding every case the plan must tell apart."""
    files = {
        "data/x.csv": b"x-bytes\n",
        "data/nosha_twin.csv": b"nosha twin\n",
        "data_archive/drive-legacy/A/data/conflict.csv": b"LOCAL DIFFERENT\n",
        "data_archive/drive-legacy/A/markers/done.flag": b"",
        "data_processed/ibkr/flex_credentials.json": b'{"t":"s"}',
        "_logs/run.log": b"log\n",
    }
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.folder("parentB", "root", "pB")
    d.folder("ro", "pB", "areaB")
    d.folder("G", "root", "areaG")
    data = d.folder("data", "areaA")
    other = d.folder("other", "areaA")
    ibkr = d.folder("ibkr", "areaA")
    markers = d.folder("markers", "areaA")
    ids = {
        "x": d.file("x.csv", data, b"x-bytes\n"),
        "new": d.file("new.csv", data, b"only on drive\n"),
        "conflict": d.file("conflict.csv", data, b"DRIVE VERSION\n"),
        "nosha": d.file("nosha.csv", data, b"nosha twin\n", sha=False),
        "nosha_unique": d.file("nosha_unique.csv", data, b"no sha, unique\n", sha=False),
        "lying": d.file(
            "lying.csv",
            data,
            b"NOSHA TWIN\n",
            sha=False,
            md5=hashlib.md5(b"nosha twin\n").hexdigest(),
        ),
        "dup1": d.file("dup1.csv", data, b"shared\n"),
        "dup2": d.file("dup2.csv", other, b"shared\n"),
        "Case": d.file("Case.csv", data, b"upper\n"),
        "case": d.file("case.csv", data, b"lower\n"),
        "bad": d.file("bad:name.csv", data, b"bad name\n"),
        "con": d.file("CON.csv", data, b"reserved\n"),
        "fullwidth": d.file("a：b.csv", data, b"rclone would rewrite this name\n"),
        "twin_a": d.file("twin.csv", data, b"twin a\n"),
        "twin_b": d.file("twin.csv", data, b"twin b\n"),
        "cred": d.file("flex_credentials.json", ibkr, b'{"t":"drive"}'),
        "rclone_conf": d.file("rclone.conf", ibkr, b"[gdrive]\n"),
        "done": d.file("done.flag", markers, b""),
        "newflag": d.file("new.flag", markers, b""),
        "multi": d.file("multi.csv", data, b"two parents\n", parents=[data, "elsewhere"]),
        "vendor": d.file("vendor.csv", "areaB", b"vendor only\n"),
        "x_ro": d.file("x_copy.csv", "areaB", b"x-bytes\n"),
    }
    outside = d.folder("personal", "root")
    d.file("private.txt", outside, b"never listed\n")
    ids["shortcut"] = d.special(
        "link",
        data,
        dc.SHORTCUT,
        shortcutDetails={"targetId": outside, "targetMimeType": dc.FOLDER},
    )
    ids["gdoc"] = d.special("notes", data, "application/vnd.google-apps.document")
    gitdir = d.folder(".git", "areaG")
    objects = d.folder("objects", gitdir)
    ids["gitcfg"] = d.file("config", gitdir, b"[remote]\n")
    ids["loose"] = d.file("c" * 38, d.folder("ab", objects), b"zlib-ish")
    ids["pack"] = d.file("pack-" + "d" * 40 + ".pack", d.folder("pack", objects), b"PACK...")
    areas = [
        {"name": "A", "id": "areaA", "parent": "root", "folder": "A", "mode": "consolidate"},
        {"name": "B/ro", "id": "areaB", "parent": "pB", "folder": "ro", "mode": "read-only"},
        {"name": "G", "id": "areaG", "parent": "root", "folder": "G", "mode": "consolidate"},
    ]
    w = _env(tmp_path, monkeypatch, d, areas, files)
    w["ids"] = ids
    return w


def _census(w, out="c.json") -> int:
    return dc.main(
        ["census", "--remote", "fake:", "--areas", str(w["areas"]), "--out", str(w["tmp"] / out)]
    )


def _plan(w) -> dict:
    t = w["tmp"]
    assert _census(w) == 0
    assert dc.main(["inventory", "--root", str(w["root"]), "--out", str(t / "i.json")]) == 0
    args = ["plan", "--census", str(t / "c.json"), "--inventory", str(t / "i.json")]
    assert dc.main([*args, "--out", str(t / "p.json")]) == 0
    return json.loads((t / "p.json").read_text(encoding="utf-8"))


def _bytecheck(w) -> dict:
    t = w["tmp"]
    args = ["bytecheck", "--plan", str(t / "p.json"), "--inventory", str(t / "i.json")]
    args += ["--root", str(w["root"]), "--remote", "fake:", "--tmp", str(t / "bc")]
    assert dc.main(args) == 0
    return json.loads((t / "p.json").read_text(encoding="utf-8"))


def _copy(w, *extra) -> int:
    args = [
        "copy",
        "--plan",
        str(w["tmp"] / "p.json"),
        "--root",
        str(w["root"]),
        "--remote",
        "fake:",
    ]
    return dc.main([*args, "--reserve-gb", "0", *extra])


def _verify(w) -> int:
    return dc.main(["verify", "--plan", str(w["tmp"] / "p.json"), "--root", str(w["root"])])


def _by_id(plan: dict) -> dict:
    return {r["id"]: r for r in plan["rows"]}


def _copy_logs(w) -> list[Path]:
    """Every copy log the runs made beside the plan, oldest first (each run starts its own)."""
    return sorted(w["tmp"].glob("p_copy-*.jsonl"), key=lambda p: p.stat().st_mtime_ns)


def _copy_log_lines(w) -> list[str]:
    return [x for p in _copy_logs(w) for x in p.read_text(encoding="utf-8").splitlines()]


def _fetched(w) -> list[str]:
    return w["log"].read_text(encoding="utf-8").split()


def _root_hashes(root: Path) -> dict:
    out = {}
    for p in root.rglob("*"):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _one_area(tmp_path, monkeypatch, drive: FakeDrive, files=None, name="A", mode="consolidate"):
    areas = [{"name": name, "id": "areaA", "parent": "root", "folder": name, "mode": mode}]
    return _env(tmp_path, monkeypatch, drive, areas, files or {})


# ---------------------------------------------------------------- census


def test_census_lists_every_object_and_never_follows_a_shortcut(world):
    assert _census(world) == 0
    doc = json.loads((world["tmp"] / "c.json").read_text(encoding="utf-8"))
    names = {o["name"] for a in doc["areas"] for o in a["objects"]}
    assert "private.txt" not in names and "personal" not in names  # behind the shortcut
    assert {"link", "notes", "flex_credentials.json"} <= names
    # swe-data/ is recorded where it is, by its id (D36), not looked for by name.
    swe = doc["swe_data"]
    assert (swe["id"], swe["parents"], swe["trashed"]) == (
        dc.SWE_DATA["id"],
        [dc.PROJECT_FOLDER_ID],
        False,
    )
    a = next(a for a in doc["areas"] if a["name"] == "A")
    link = next(o for o in a["objects"] if o["name"] == "link")
    assert link["mime"] == dc.SHORTCUT and link["target_mime"] == dc.FOLDER
    done = next(o for o in a["objects"] if o["name"] == "done.flag")
    assert done["size"] == 0  # rclone omits a zero size; the empty MD5 restores it


def test_census_recovers_when_drive_answers_several_parents_with_nothing(world, monkeypatch):
    assert _census(world, "c1.json") == 0
    monkeypatch.setenv("FAKE_MULTI_EMPTY", "1")
    assert _census(world, "c2.json") == 0
    ids = []
    for f in ("c1.json", "c2.json"):
        doc = json.loads((world["tmp"] / f).read_text(encoding="utf-8"))
        ids.append(sorted(o["id"] for a in doc["areas"] for o in a["objects"]))
    assert ids[0] == ids[1] and len(ids[0]) > 20


def test_census_stops_when_its_totals_differ_from_rclone_size(world, monkeypatch):
    monkeypatch.setenv("FAKE_SIZE_OFFSET", "1")
    assert _census(world) == 2
    assert not (world["tmp"] / "c.json").exists()


def test_census_refuses_an_area_whose_id_does_not_match(world, tmp_path):
    bad = json.loads(world["areas"].read_text(encoding="utf-8"))
    bad[0]["id"] = "not-the-folder"
    p = tmp_path / "bad_areas.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    args = ["census", "--remote", "fake:", "--areas", str(p), "--out", str(tmp_path / "c.json")]
    assert dc.main(args) == 2


@pytest.mark.parametrize("name", ["a\\b", "x/../y", "", "a b", ".", "CON", "A.", "x/./y"])
def test_census_refuses_an_unsafe_area_name(world, tmp_path, name):
    bad = json.loads(world["areas"].read_text(encoding="utf-8"))
    bad[0]["name"] = name
    p = tmp_path / "bad_areas.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    args = ["census", "--remote", "fake:", "--areas", str(p), "--out", str(tmp_path / "c.json")]
    assert dc.main(args) == 2


# Card 2a-ii brings the Theta trees home one ticker folder at a time: a folder named as a
# hive partition (ticker=AAPL) is an area of its own.
KV_AREA = "SmartWheelData/data_processed/theta/option_history/ticker=AAPL"


@pytest.mark.parametrize(
    "name",
    [
        "ticker=AAPL",
        KV_AREA,
        "SmartWheelData/data_processed/theta/option_history_banded_backup_2026-06-01/ticker=AAPL",
        "x/ticker=BRK.B",
        "x/expiration=2016-01-22",
        "a=b/c=d",
        "a1.b/c",
        "x/ticker=BRK_B",
    ],
)
def test_an_area_name_may_hold_one_key_value_part(name):
    # Accepted: _check_areas raises ToolError on a name it refuses, and returns None
    # when every name passes.
    assert dc._check_areas([{"name": name, "mode": "consolidate"}]) is None


@pytest.mark.parametrize("name", ["a/b\n", "ticker=AAPL\n"])
def test_the_key_value_rule_itself_refuses_a_trailing_newline(name):
    # Python's "$" also matches before a final newline, so the rule ends in "\Z".
    assert not dc.AREA_NAME.match(name)


def test_census_takes_an_area_named_with_a_key_value_part(world, tmp_path):
    areas = json.loads(world["areas"].read_text(encoding="utf-8"))
    areas[0]["name"] = "x/ticker=AAPL"
    p = tmp_path / "kv_areas.json"
    p.write_text(json.dumps(areas), encoding="utf-8")
    out = tmp_path / "c.json"
    assert dc.main(["census", "--remote", "fake:", "--areas", str(p), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["areas"][0]["name"] == "x/ticker=AAPL"


@pytest.mark.parametrize(
    "name",
    [
        "=AAPL",
        "ticker=",
        "=",
        "a==b",
        "a=b=c",
        "ticker=.",
        "ticker =AAPL",
        "ticker=AA PL",
        "ticker=A$B",
        "ticker=/AAPL",
        "x/=y",
        "ticker=AAPL\n",
    ],
)
def test_census_refuses_a_malformed_key_value_area_name(world, tmp_path, capsys, name):
    bad = json.loads(world["areas"].read_text(encoding="utf-8"))
    bad[0]["name"] = name
    p = tmp_path / "bad_areas.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    args = ["census", "--remote", "fake:", "--areas", str(p), "--out", str(tmp_path / "c.json")]
    assert dc.main(args) == 2
    assert f"area name {name!r}" in capsys.readouterr().err
    assert not (tmp_path / "c.json").exists()


# Every printable ASCII character outside the rule's own, plus a non-ASCII letter and digit.
_OTHER_CHARS = [chr(i) for i in range(32, 127) if not (chr(i).isascii() and chr(i).isalnum())]
_OTHER_CHARS = [c for c in _OTHER_CHARS if c not in "._=/-"] + ["\u00c4", "\u0663"]


@pytest.mark.parametrize("c", _OTHER_CHARS, ids=lambda c: f"U+{ord(c):04X}")
def test_a_key_value_name_refuses_any_other_character(c):
    for name in (f"ticker=A{c}B", f"a{c}b/ticker=AAPL", f"x/tic{c}ker=AAPL", f"x/ticker=A{c}B"):
        with pytest.raises(dc.ToolError):
            dc._check_areas([{"name": name, "mode": "consolidate"}])


@pytest.mark.parametrize("name", ["=AAPL", "a=b=c", "ticker=AA PL"])
def test_the_key_value_refusal_names_the_rule(name):
    with pytest.raises(dc.ToolError, match="at most one '=' inside each folder name"):
        dc._check_areas([{"name": name, "mode": "consolidate"}])


def test_a_key_value_area_puts_each_file_where_the_whole_tree_plan_does(tmp_path, monkeypatch):
    # Card 1 planned the whole SmartWheelData area; card 2a-ii plans one ticker folder as
    # its own area. Each file must come home at the path card 1's plan gave it. This tree
    # is simple. In general the two plans can differ in any field wherever the whole plan's
    # outcome depends on something the chunk's plan does not see or decides on its own,
    # for example: objects and folders outside the chunk (twins, second parents,
    # ancestors, a name that takes the path first), a conflict inside or outside the
    # folder, a path near the length limit. No list is complete; which differences stop a
    # chunk is for card 2a-ii to define.
    d = FakeDrive()
    top = d.folder("SmartWheelData", "drivetop", "swd")
    oh = d.folder("option_history", d.folder("theta", d.folder("data_processed", top)))
    aapl, msft = d.folder("ticker=AAPL", oh), d.folder("ticker=MSFT", oh)
    exp = d.folder("expiration=2016-01-22", aapl)
    data = {
        d.file("2016-01-08.parquet", aapl, b"aapl one\n"): b"aapl one\n",
        d.file("2016-01-15.parquet", aapl, b"aapl two\n"): b"aapl two\n",
        d.file("part-0.parquet", exp, b"aapl deep\n"): b"aapl deep\n",
    }
    home = d.file("2016-01-29.parquet", aapl, b"already home\n")
    other = d.file("2016-01-08.parquet", msft, b"msft one\n")
    whole = {"name": "SmartWheelData", "id": top, "parent": "drivetop"}
    whole.update({"folder": "SmartWheelData", "mode": "consolidate"})
    chunk = {"name": KV_AREA, "id": aapl, "parent": oh, "folder": "ticker=AAPL"}
    chunk["mode"] = "consolidate"
    files = {
        "data_processed/theta/option_history/ticker=AAPL/2016-01-29.parquet": b"already home\n"
    }
    w = _env(tmp_path, monkeypatch, d, [whole], files)
    by_whole = _by_id(_plan(w))
    w["areas"].write_text(json.dumps([chunk]), encoding="utf-8")
    plan = _plan(w)
    rows = plan["rows"]
    assert {r["id"] for r in rows} == {exp, home, *data}
    assert other not in {r["id"] for r in rows} and other in by_whole
    for r in rows:
        assert r["area"] == KV_AREA
        assert r["class"] == by_whole[r["id"]]["class"], r["path"]
        assert r["dest"] == by_whole[r["id"]]["dest"], r["path"]
    legacy = f"{dc.LEGACY}/{KV_AREA}"
    copies = {r["id"]: r["dest"] for r in rows if r["class"] == "copy"}
    assert sorted(copies.values()) == [
        f"{legacy}/2016-01-08.parquet",
        f"{legacy}/2016-01-15.parquet",
        f"{legacy}/expiration=2016-01-22/part-0.parquet",
    ]
    assert set(copies) == set(data) and _by_id(plan)[home]["class"] == "redundant"
    with open(w["tmp"] / "p_ledger.csv", encoding="utf-8", newline="") as fh:
        ledger = {r["id"]: (r["area"], r["dest"]) for r in csv.DictReader(fh)}
    assert ledger == {r["id"]: (r["area"], r["dest"]) for r in rows}
    assert _copy(w) == 0 and _verify(w) == 0
    for oid, dest in copies.items():
        assert (w["root"] / dest).read_bytes() == data[oid]


def test_a_file_drive_lists_without_an_md5_is_listed_not_fatal(tmp_path, monkeypatch, capsys):
    # rclone neither counts nor downloads such a file: listed, never a stop, never deletable.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    data = d.folder("data", "areaA")
    odd = d.file("odd.bin", data, b"no md5\n", md5="", sha=False)
    new = d.file("new.csv", data, b"only on drive\n")
    w = _one_area(tmp_path, monkeypatch, d)
    assert _by_id(_plan(w))[odd]["class"] == "needs-byte-check"
    assert "1 file(s) without an MD5" in capsys.readouterr().err
    rows = _by_id(_bytecheck(w))
    assert rows[odd]["class"] == "unresolved" and "download failed" in rows[odd]["reason"]
    assert not rows[odd]["deletable"]
    assert _copy(w) == 0 and (w["root"] / rows[new]["dest"]).read_bytes() == b"only on drive\n"


def test_census_names_folders_that_share_a_name_when_it_stops(tmp_path, monkeypatch, capsys):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    for _ in range(2):
        d.file("x.csv", d.folder("sub", "areaA"), b"x\n")
    w = _one_area(tmp_path, monkeypatch, d)
    monkeypatch.setenv("FAKE_SIZE_OFFSET", "1")
    assert _census(w) == 2
    assert "(here: sub)" in capsys.readouterr().err


def test_census_output_never_lands_inside_the_root(world):
    args = ["census", "--remote", "fake:", "--areas", str(world["areas"])]
    args += ["--root", str(world["root"])]
    assert dc.main([*args, "--out", str(world["root"] / "data" / "census.json")]) == 2
    assert dc.main([*args, "--out", str(world["root"] / "_logs" / "census.json")]) == 0


def test_census_treats_an_incomplete_search_as_an_error(world, monkeypatch):
    monkeypatch.setenv("FAKE_INCOMPLETE", "1")
    assert _census(world) == 2


# ---------------------------------------------------------------- plan


def test_plan_classifies_every_case(world):
    plan = _plan(world)
    rows, ids = _by_id(plan), world["ids"]
    cls = {k: rows[v]["class"] for k, v in ids.items()}
    legacy = "data_archive/drive-legacy"
    assert cls["x"] == "redundant" and rows[ids["x"]]["twin"] == "data/x.csv"
    assert cls["new"] == "copy" and rows[ids["new"]]["dest"] == f"{legacy}/A/data/new.csv"
    # Same path as a root file with other bytes: never over it.
    assert cls["conflict"] == "copy"
    conflict = f"{legacy}/A/_conflicts/{ids['conflict']}/conflict.csv"
    assert rows[ids["conflict"]]["dest"] == conflict
    # No SHA-256 on Drive: a missing hash never counts as a match; no destination yet.
    assert cls["nosha"] == cls["lying"] == "needs-byte-check"
    assert rows[ids["nosha"]]["dest"] == ""
    assert cls["nosha_unique"] == "copy"
    assert cls["dup1"] == "copy" and cls["dup2"] == "duplicate"
    assert rows[ids["dup2"]]["twin"] == rows[ids["dup1"]]["dest"]
    assert {rows[ids["Case"]]["dest"], rows[ids["case"]]["dest"]} == {
        f"{legacy}/A/data/Case.csv",
        f"{legacy}/A/_conflicts/{ids['case']}/case.csv",
    }
    for key in ("bad", "con", "fullwidth"):  # unsafe, reserved, rewritten by rclone
        assert rows[ids[key]]["dest"] == f"{legacy}/A/data/_drive-{ids[key]}"
    assert cls["twin_a"] == cls["twin_b"] == "copy"
    assert rows[ids["twin_a"]]["dest"] != rows[ids["twin_b"]]["dest"]
    assert not rows[ids["twin_a"]]["deletable"] and not rows[ids["twin_b"]]["deletable"]
    # A second parent outside the area: a path that cannot be checked, so it stays on Drive.
    assert cls["multi"] == "unresolved" and "outside the area" in rows[ids["multi"]]["reason"]
    for key in ("shortcut", "gdoc", "cred", "rclone_conf", "gitcfg"):
        assert cls[key] == "unresolved" and rows[ids[key]]["dest"] == "", key
    assert "credential" in rows[ids["gitcfg"]]["reason"]
    assert cls["done"] == "redundant" and cls["newflag"] == "copy"
    assert cls["vendor"] == "copy" and not rows[ids["vendor"]]["deletable"]
    assert cls["x_ro"] == "redundant" and not rows[ids["x_ro"]]["deletable"]
    assert rows[ids["vendor"]]["dest"] == f"{legacy}/B/ro/vendor.csv"
    assert cls["loose"] == cls["pack"] == "copy"  # only bytes count: git objects come home
    # Deletable only once the bytes are home: a copy is not, until the plan after it lands.
    assert rows[ids["x"]]["deletable"] and not rows[ids["new"]]["deletable"]
    assert not any(r["deletable"] for r in plan["rows"] if r["class"] != "redundant")
    assert plan["excluded"] == ["data_processed/ibkr/flex_credentials.json"]
    assert all(not r["dest"] or r["dest"].startswith(legacy + "/") for r in plan["rows"])


def test_plan_is_deterministic(world):
    a = _plan(world)["rows"]
    b = _plan(world)["rows"]
    assert a == b


def test_sha256_decides_even_when_size_and_md5_agree(tmp_path):
    """A Drive object listing a root file's size and MD5 but another SHA-256 is not that file."""
    body = b"same size and md5\n"
    md5 = hashlib.md5(body).hexdigest()
    obj = {
        "id": "o1",
        "name": "f.csv",
        "mime": "text/csv",
        "size": len(body),
        "md5": md5,
        "sha256": "0" * 64,
        "parents": ["areaA"],
        "created": None,
        "modified": None,
        "target": None,
        "target_mime": None,
    }
    census_doc = {
        "generated": "g",
        "areas": [
            {
                "name": "A",
                "id": "areaA",
                "mode": "consolidate",
                "root_parents": ["root"],
                "objects": [obj],
            }
        ],
    }
    root_file = {
        "path": "data/f.csv",
        "size": len(body),
        "md5": md5,
        "sha256": hashlib.sha256(body).hexdigest(),
        "excluded": False,
    }
    inv = {"generated": "i", "root": str(tmp_path), "dirs": [], "files": [root_file]}
    row = dc.build_plan(census_doc, inv)["rows"][0]
    assert row["class"] == "copy"


def test_the_plan_keeps_no_hash_of_what_it_keeps_on_drive(tmp_path):
    # Whatever the census kept: here one that kept the hashes of a file also in secrets/.
    body = b"a secret\n"

    def obj(oid, name, mime, parents, data=None):
        return {
            "id": oid,
            "name": name,
            "mime": mime,
            "size": len(data) if data is not None else None,
            "md5": hashlib.md5(data).hexdigest() if data is not None else None,
            "sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
            "parents": parents,
            "created": None,
            "modified": None,
            "target": None,
            "target_mime": None,
        }

    objects = [
        obj("d1", "data", dc.FOLDER, ["areaA"]),
        obj("s1", "secrets", dc.FOLDER, ["areaA"]),
        obj("o1", "keys.csv", "text/csv", ["d1", "s1"], body),
    ]
    area = {"name": "A", "id": "areaA", "mode": "consolidate", "root_parents": ["root"]}
    census_doc = {"generated": "t", "areas": [{**area, "objects": objects}]}
    inv = {"generated": "t", "root": str(tmp_path), "files": [], "dirs": [], "links": []}
    row = _by_id(dc.build_plan(census_doc, inv))["o1"]
    assert row["class"] == "unresolved" and row["md5"] == "withheld" and row["sha256"] is None


def test_an_object_whose_hashes_the_census_withheld_is_never_classed(tmp_path):
    # Whatever the reason the census kept no hash, the plan never copies or matches it.
    obj = {
        "id": "o1",
        "name": "f.csv",
        "mime": "text/csv",
        "size": 3,
        "md5": "withheld",
        "sha256": None,
        "parents": ["areaA"],
        "created": None,
        "modified": None,
        "target": None,
        "target_mime": None,
    }
    census_doc = {
        "generated": "t",
        "areas": [
            {
                "name": "A",
                "id": "areaA",
                "mode": "consolidate",
                "root_parents": ["root"],
                "objects": [obj],
            }
        ],
    }
    inv = {"generated": "t", "root": str(tmp_path), "files": [], "dirs": [], "links": []}
    row = dc.build_plan(census_doc, inv)["rows"][0]
    assert row["class"] == "unresolved" and row["dest"] == "" and not row["deletable"]


def test_what_a_folder_shared_by_two_areas_holds_stays_on_drive(tmp_path, monkeypatch):
    # Seen from each area, the folder's other parent is outside it: a path not checked.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.folder("B", "root", "areaB")
    shared = d.folder("shared", "areaA", parents=["areaA", "areaB"])
    child = d.file("c.csv", shared, b"in two areas\n")
    areas = [
        {"name": "A", "id": "areaA", "parent": "root", "folder": "A", "mode": "consolidate"},
        {"name": "B", "id": "areaB", "parent": "root", "folder": "B", "mode": "read-only"},
    ]
    w = _env(tmp_path, monkeypatch, d, areas, {"data/other.csv": b"other\n"})
    rows = [r for r in _plan(w)["rows"] if r["id"] == child]
    assert [r["class"] for r in rows] == ["unresolved", "unresolved"]
    assert not any(r["dest"] or r["deletable"] for r in rows)


@pytest.mark.parametrize("layout", ["nested areas", "moved to the next area"])
def test_the_census_stops_on_an_object_that_changed_while_it_ran(tmp_path, monkeypatch, layout):
    # The census lists one area after another. An object updated (or moved and updated)
    # between two listings has one id and two sets of bytes: a plan from it could call
    # the id deletable while its new bytes are nowhere in the root.
    old, new = b"old bytes\n", b"NEW bytes, only on Drive\n"
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    a = {"name": "A", "id": "areaA", "parent": "root", "folder": "A", "mode": "consolidate"}
    if layout == "nested areas":
        d.folder("vendor", "areaA", "areaB")
        b = {
            "name": "B",
            "id": "areaB",
            "parent": "areaA",
            "folder": "vendor",
            "mode": "consolidate",
        }
        oid = d.file("prices.csv", "areaB", old)
    else:
        d.folder("B", "root", "areaB")
        b = {"name": "B", "id": "areaB", "parent": "root", "folder": "B", "mode": "consolidate"}
        oid = d.file("prices.csv", "areaA", old)
    w = _env(tmp_path, monkeypatch, d, [a, b], {"data/prices.csv": old})
    real_listing = dc.rclone_listing

    def list_then_change(remote, folder_id):
        out = real_listing(remote, folder_id)
        if folder_id == "areaA":  # A is listed and checked; then the file changes on Drive
            o = next(o for o in d.objects if o["id"] == oid)
            o["size"] = str(len(new))
            o["md5Checksum"] = hashlib.md5(new).hexdigest()
            o["sha256Checksum"] = hashlib.sha256(new).hexdigest()
            if layout != "nested areas":
                o["parents"] = ["areaB"]
            d.content[oid] = new.hex()
            d.save(tmp_path / "drive.json")
        return out

    monkeypatch.setattr(dc, "rclone_listing", list_then_change)
    assert _census(w) == 2
    assert not (w["tmp"] / "c.json").exists()


def test_a_folder_with_two_parents_in_the_area_stops_the_census(tmp_path, monkeypatch):
    # rclone's walk by path lists such a folder under each parent, so it counts what the
    # folder holds twice, and the totals differ. (The fake counts that way only on request;
    # the tests of what a plan does with such a folder use its default count.)
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    one, two = d.folder("one", "areaA"), d.folder("two", "areaA")
    shared = d.folder("shared", one, parents=[one, two])
    d.file("x.csv", shared, b"x-bytes\n")
    w = _one_area(tmp_path, monkeypatch, d)
    monkeypatch.setenv("FAKE_SIZE_BY_PATH", "1")
    assert _census(w) == 2


def test_a_folder_loop_never_hides_a_credential_folder(tmp_path, monkeypatch):
    # "data" sits in the area root and, as a second parent, in its own child "secrets":
    # through the loop, everything in data/ is also under secrets/.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.folder("data", "areaA", oid="f1", parents=["areaA", "f2"])
    d.folder("secrets", "f1", oid="f2")
    inner = d.file("prices.csv", "f2", b"a file inside secrets/\n", oid="f3")
    outer = d.file("volumes.csv", "f1", b"a file inside data/\n", oid="f4")
    w = _one_area(tmp_path, monkeypatch, d)
    rows = _by_id(_plan(w))
    census = json.loads((w["tmp"] / "c.json").read_text(encoding="utf-8"))
    objs = {o["id"]: o for o in census["areas"][0]["objects"]}
    for oid in (inner, outer):
        assert objs[oid]["sha256"] is None and rows[oid]["sha256"] is None, oid
        assert rows[oid]["class"] == "unresolved" and rows[oid]["dest"] == "", oid


def test_a_loop_through_first_parents_still_gives_a_plan(tmp_path, monkeypatch):
    # "data" lists its own child "sub" as its first parent, the area root second.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.folder("data", "areaA", oid="f1", parents=["f2", "areaA"])
    d.folder("sub", "f1", oid="f2")
    oid = d.file("prices.csv", "f2", b"x\n", oid="f3")
    w = _one_area(tmp_path, monkeypatch, d)
    row = _by_id(_plan(w))[oid]
    assert row["path"] == "data/sub/prices.csv"
    assert row["class"] == "unresolved" and row["dest"] == "" and not row["deletable"]


def test_a_file_whose_other_parent_is_outside_every_area_stays_on_drive(tmp_path, monkeypatch):
    # Its other folder could be anyone's "credentials/": the census never saw its path.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("data.csv", "areaA", b"two homes\n", parents=["areaA", "external-credentials"])
    w = _one_area(tmp_path, monkeypatch, d)
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "unresolved" and row["dest"] == ""
    census = json.loads((w["tmp"] / "c.json").read_text(encoding="utf-8"))
    o = next(o for o in census["areas"][0]["objects"] if o["id"] == oid)
    assert o["sha256"] is None and o["md5"] == "withheld"


def test_a_destination_that_cannot_be_placed_is_listed_not_fatal(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("f.csv", "areaA", b"drive bytes\n")
    files = {
        "data_archive/drive-legacy/A/f.csv": b"other bytes 1\n",
        f"data_archive/drive-legacy/A/_conflicts/{oid}/f.csv": b"other bytes 2\n",
    }
    w = _one_area(tmp_path, monkeypatch, d, files)
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "unresolved" and "no free destination" in row["reason"]
    assert row["dest"] == ""


def test_only_bytes_already_home_are_deletable(world, monkeypatch):
    _plan(world)
    _bytecheck(world)
    ids = world["ids"]
    monkeypatch.setenv("FAKE_FAIL_IDS", ids["dup1"])
    assert _copy(world) == 4  # dup1 never lands
    rows = _by_id(_plan(world))  # the plan made after the copies
    assert rows[ids["dup1"]]["class"] == "copy" and not rows[ids["dup1"]]["deletable"]
    assert rows[ids["dup2"]]["class"] == "duplicate" and not rows[ids["dup2"]]["deletable"]
    for key in ("new", "conflict", "x"):  # landed, or home all along
        assert rows[ids[key]]["class"] == "redundant" and rows[ids[key]]["deletable"], key
    # Landed too, but Drive lists no SHA-256 for it: a byte check first, as ever.
    assert rows[ids["nosha_unique"]]["class"] == "needs-byte-check"
    assert not rows[ids["nosha_unique"]]["deletable"]
    assert rows[ids["x_ro"]]["class"] == "redundant" and not rows[ids["x_ro"]]["deletable"]


@pytest.mark.parametrize("order", ["AB", "BA"])
def test_an_object_is_deletable_only_if_every_row_naming_it_is(tmp_path, monkeypatch, order):
    # A read-only area nested in a consolidate area: the same object, redundant and at a
    # unique path through both. Any rule but "every row" (per row, first or last row
    # wins, any row) marks it deletable in one order or the other.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.folder("vendor", "areaA", "areaB")
    oid = d.file("x.csv", "areaB", b"x-bytes\n")
    a = {"name": "A", "id": "areaA", "parent": "root", "folder": "A", "mode": "consolidate"}
    b = {"name": "B", "id": "areaB", "parent": "areaA", "folder": "vendor", "mode": "read-only"}
    areas = [a, b] if order == "AB" else [b, a]
    w = _env(tmp_path, monkeypatch, d, areas, {"data/x.csv": b"x-bytes\n"})
    rows = [r for r in _plan(w)["rows"] if r["id"] == oid]
    assert len(rows) == 2 and all(r["path_unique"] for r in rows)
    assert not any(r["deletable"] for r in rows)


def test_an_area_whose_root_has_a_second_parent_is_never_cleaned(tmp_path, monkeypatch):
    # Its root also sits in another project's folder: every item in it is there too.
    d = FakeDrive()
    d.folder("A", "root", "areaA", parents=["root", "other-project-folder"])
    oid = d.file("x.csv", d.folder("data", "areaA"), b"x-bytes\n")
    w = _one_area(tmp_path, monkeypatch, d, {"data/x.csv": b"x-bytes\n"})
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "unresolved" and not row["path_unique"] and not row["deletable"]


def test_an_empty_file_drive_lists_without_a_sha256_needs_a_byte_check(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("done.flag", "areaA", b"", sha=False)
    w = _one_area(tmp_path, monkeypatch, d, {"data_archive/drive-legacy/A/done.flag": b""})
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "needs-byte-check" and not row["deletable"]


def test_an_empty_file_is_home_only_under_its_own_name(tmp_path, monkeypatch):
    # NTFS keeps "straße" and "strasse" apart; the wider clash key must not join them.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("straße.flag", "areaA", b"")
    w = _one_area(tmp_path, monkeypatch, d, {"data_archive/drive-legacy/A/strasse.flag": b""})
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "copy" and not row["deletable"]
    assert row["dest"] == f"data_archive/drive-legacy/A/_conflicts/{oid}/straße.flag"


def test_a_later_row_of_the_same_object_mirrors_the_first(tmp_path, monkeypatch):
    # Area B nested in A: the object's first row (A) finds no free destination.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.folder("vendor", "areaA", "areaB")
    oid = d.file("prices.csv", "areaB", b"in two areas\n")
    areas = [
        {"name": "A", "id": "areaA", "parent": "root", "folder": "A", "mode": "consolidate"},
        {"name": "B", "id": "areaB", "parent": "areaA", "folder": "vendor", "mode": "consolidate"},
    ]
    files = {
        "data_archive/drive-legacy/A/vendor/prices.csv": b"other bytes 1\n",
        f"data_archive/drive-legacy/A/_conflicts/{oid}/prices.csv": b"other bytes 2\n",
    }
    w = _env(tmp_path, monkeypatch, d, areas, files)
    rows = [r for r in _plan(w)["rows"] if r["id"] == oid]
    assert [(r["area"], r["class"]) for r in rows] == [("A", "unresolved"), ("B", "unresolved")]
    assert rows[1]["reason"] == (
        "the same Drive object as A/vendor/prices.csv: no free destination under the root"
    )
    assert not any(r["dest"] or r["deletable"] for r in rows)


@pytest.mark.parametrize("order", ["outer first", "inner first"])
def test_an_object_unsafe_in_one_area_is_unsafe_in_every_area(tmp_path, monkeypatch, order):
    # Area B nested in A under "tokens/": B alone sees nothing wrong with the file.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    tokens = d.folder("tokens", "areaA")
    d.folder("vendor", tokens, "areaB")
    oid = d.file("prices.csv", "areaB", b"in two areas\n")
    a = {"name": "A", "id": "areaA", "parent": "root", "folder": "A", "mode": "consolidate"}
    b = {"name": "B", "id": "areaB", "parent": tokens, "folder": "vendor", "mode": "consolidate"}
    w = _env(tmp_path, monkeypatch, d, [a, b] if order == "outer first" else [b, a], {})
    rows = {r["area"]: r for r in _plan(w)["rows"] if r["id"] == oid}
    assert {k: r["class"] for k, r in rows.items()} == {"A": "unresolved", "B": "unresolved"}
    assert rows["B"]["reason"] == (
        "credential-shaped name: never read or copied (as seen in area A)"
    )
    assert not any(r["dest"] or r["deletable"] for r in rows.values())
    census = json.loads((w["tmp"] / "c.json").read_text(encoding="utf-8"))
    kept = [
        (o["md5"], o["sha256"]) for x in census["areas"] for o in x["objects"] if o["id"] == oid
    ]
    assert kept == [("withheld", None), ("withheld", None)]  # no hash kept in either area
    assert _copy(w) == 0 and _fetched(w) == []


def test_bytecheck_settles_an_object_reached_through_two_areas_once(tmp_path, monkeypatch):
    # Area B nested in A: the same object, fully censused through both.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.folder("vendor", "areaA", "areaB")
    body = b"no SHA-256, and its MD5 is not unique\n"
    oid = d.file("f.csv", "areaB", body, sha=False)
    areas = [
        {"name": "A", "id": "areaA", "parent": "root", "folder": "A", "mode": "consolidate"},
        {"name": "B", "id": "areaB", "parent": "areaA", "folder": "vendor", "mode": "consolidate"},
    ]
    w = _env(tmp_path, monkeypatch, d, areas, {"data/f.csv": body})
    rows = [r for r in _plan(w)["rows"] if r["id"] == oid]
    assert [r["class"] for r in rows] == ["needs-byte-check", "needs-byte-check"]
    rows = [r for r in _bytecheck(w)["rows"] if r["id"] == oid]
    assert _fetched(w) == [oid]  # downloaded once, through its first row
    assert [r["class"] for r in rows] == ["redundant", "duplicate"]
    assert rows[1]["twin"] == rows[0]["twin"] == "data/f.csv"


def test_a_folder_with_a_second_parent_outside_every_area_is_never_cleaned(tmp_path, monkeypatch):
    # Trashing the file by id would also take it out of the other project's folder.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    f = d.folder("f", "areaA", parents=["areaA", "someone-elses-folder"])
    oid = d.file("x.csv", f, b"x-bytes\n")
    w = _one_area(tmp_path, monkeypatch, d, {"data/x.csv": b"x-bytes\n"})
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "unresolved" and not row["path_unique"] and not row["deletable"]


@pytest.mark.parametrize("first", ["data", "secrets"])
def test_a_file_in_two_folders_is_judged_on_every_path(tmp_path, monkeypatch, first):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    data, secrets = d.folder("data", "areaA"), d.folder("secrets", "areaA")
    parents = [data, secrets] if first == "data" else [secrets, data]
    oid = d.file("keys.csv", data, b"a secret\n", parents=parents)
    w = _one_area(tmp_path, monkeypatch, d)
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "unresolved" and row["dest"] == "" and not row["deletable"]
    census = json.loads((w["tmp"] / "c.json").read_text(encoding="utf-8"))
    o = next(o for o in census["areas"][0]["objects"] if o["id"] == oid)
    assert o["sha256"] is None and o["md5"] == "withheld"


def test_what_a_two_parent_folder_holds_is_judged_on_every_path(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    data, tokens = d.folder("data", "areaA"), d.folder("tokens", "areaA")
    shared = d.folder("shared", data, parents=[data, tokens])
    oid = d.file("x.csv", shared, b"reached through tokens/ too\n")
    w = _one_area(tmp_path, monkeypatch, d)
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "unresolved" and "credential" in row["reason"]


def test_an_object_with_too_many_paths_stays_on_drive(tmp_path, monkeypatch):
    # Seven levels of folders with two parents each: 2**7 = 128 paths to the file below.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    level = [d.folder("a0", "areaA"), d.folder("b0", "areaA")]
    for i in range(1, 8):
        level = [d.folder(f"{c}{i}", level[0], parents=list(level)) for c in "ab"]
    oid = d.file("deep.csv", level[0], b"deep\n")
    w = _one_area(tmp_path, monkeypatch, d)
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "unresolved" and "more than 64 paths" in row["reason"]


def test_a_census_without_its_area_roots_parents_makes_nothing_deletable(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("x.csv", d.folder("data", "areaA"), b"x-bytes\n")
    w = _one_area(tmp_path, monkeypatch, d, {"data/x.csv": b"x-bytes\n"})
    _plan(w)
    t = w["tmp"]
    doc = json.loads((t / "c.json").read_text(encoding="utf-8"))
    for area in doc["areas"]:
        del area["root_parents"]
    (t / "c.json").write_text(json.dumps(doc), encoding="utf-8")
    args = ["plan", "--census", str(t / "c.json"), "--inventory", str(t / "i.json")]
    assert dc.main([*args, "--out", str(t / "p.json")]) == 0
    row = _by_id(json.loads((t / "p.json").read_text(encoding="utf-8")))[oid]
    assert row["class"] == "unresolved" and not row["path_unique"] and not row["deletable"]


def test_a_name_is_counted_under_every_folder_it_is_in(tmp_path, monkeypatch):
    # X sits in p1 and p2; Y, in p2 only, has X's name: p2/x.csv names two objects.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    p1, p2 = d.folder("p1", "areaA"), d.folder("p2", "areaA")
    d.file("x.csv", p1, b"x one\n", parents=[p1, p2])
    y = d.file("x.csv", p2, b"x two\n")
    w = _one_area(tmp_path, monkeypatch, d, {"data/y.csv": b"x two\n"})
    row = _by_id(_plan(w))[y]
    assert row["class"] == "redundant" and not row["path_unique"] and not row["deletable"]


def test_an_empty_file_is_home_only_under_its_exact_name(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("done.flag", "areaA", b"")
    w = _one_area(tmp_path, monkeypatch, d, {"data_archive/drive-legacy/A/Done.flag": b""})
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "copy" and not row["deletable"]  # a case variant: copied beside it


@pytest.mark.parametrize("layout", ["git folder", "a second objects, listed last", "no HEAD"])
def test_a_file_named_config_stays_on_drive_whatever_its_folder_holds(
    tmp_path, monkeypatch, layout
):
    # A git folder can come without its ".git" name, and Drive lets two children share a
    # name: judged by what sits beside it, its config could pass as data.
    d = FakeDrive()
    d.folder("G", "root", "areaA")
    if layout != "no HEAD":
        d.file("HEAD", "areaA", b"ref: refs/heads/main\n")
    d.folder("objects", "areaA", "objM")
    if layout == "a second objects, listed last":
        d.file("objects", "areaA", b"a file named objects\n", oid="objZ")
    cfg = d.file("config", "areaA", b"[core]\n\tbare = false\n")
    w = _one_area(tmp_path, monkeypatch, d, name="G")
    row = _by_id(_plan(w))[cfg]
    assert row["class"] == "unresolved" and row["reason"].startswith("credential-shaped")
    assert row["dest"] == "" and row["sha256"] is None


def test_no_hash_of_a_credential_file_is_kept(world):
    plan = _plan(world)
    census = json.loads((world["tmp"] / "c.json").read_text(encoding="utf-8"))
    objects = {o["id"]: o for a in census["areas"] for o in a["objects"]}
    ids = world["ids"]
    for key in ("cred", "rclone_conf", "gitcfg"):  # by name, and .git/config by its path
        assert objects[ids[key]]["sha256"] is None, key
        assert objects[ids[key]]["md5"] == "withheld", key
    assert objects[ids["x"]]["sha256"]  # data keeps its hashes
    for r in plan["rows"]:
        if dc.credential_shaped(r["path"]):
            assert r["sha256"] is None and r["md5"] in (None, "withheld"), r["path"]


def test_a_credential_file_drive_lists_without_an_md5_never_needs_a_byte_check(
    tmp_path, monkeypatch
):
    # No hash for the census to withhold: only the plan's verdict keeps it from a download.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("rclone.conf", d.folder("cfg", "areaA"), b"[gdrive]\n", md5="", sha=False)
    w = _one_area(tmp_path, monkeypatch, d)
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "unresolved" and row["reason"].startswith("credential-shaped")
    assert row["md5"] is None and row["sha256"] is None


def test_a_destination_that_would_look_credential_shaped_is_never_used(tmp_path, monkeypatch):
    # _drive-<id> and _conflicts/<id>/ carry the id; a copy there would be left out of
    # the inventory, SHA256SUMS and swe-data.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("bad:name.csv", d.folder("data", "areaA"), b"bytes\n", oid="idtoken0001")
    w = _one_area(tmp_path, monkeypatch, d)
    row = _by_id(_plan(w))[oid]
    assert row["class"] == "unresolved" and "no free destination" in row["reason"]


def test_the_logs_folder_is_skipped_in_any_case(tmp_path, monkeypatch):
    files = {"_Logs/x.csv": b"x\n", "data/y.csv": b"y\n"}
    w = _one_area(tmp_path, monkeypatch, FakeDrive(), files)
    out = w["tmp"] / "i.json"
    assert dc.main(["inventory", "--root", str(w["root"]), "--out", str(out)]) == 0
    inv = json.loads(out.read_text(encoding="utf-8"))
    assert [f["path"] for f in inv["files"]] == ["data/y.csv"]


def test_the_two_never_overwrite_primitives_refuse_an_existing_file(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"new bytes\n")
    dst = tmp_path / "out" / "dst.bin"
    dst.parent.mkdir()
    dst.write_bytes(b"existing bytes\n")
    with pytest.raises(FileExistsError):
        dc._copy_new(str(src), dst)
    assert dst.read_bytes() == b"existing bytes\n"
    with pytest.raises(FileExistsError):
        dc._publish(src, dst)
    assert dst.read_bytes() == b"existing bytes\n" and src.read_bytes() == b"new bytes\n"
    fresh = tmp_path / "out" / "fresh.bin"
    dc._publish(src, fresh)
    assert fresh.read_bytes() == b"new bytes\n" and not src.exists()


def test_publish_falls_back_only_when_the_volume_cannot_hold_a_hard_link(tmp_path, monkeypatch):
    src = tmp_path / "s.bin"
    src.write_bytes(b"bytes\n")
    dst = tmp_path / "out" / "d.bin"

    def busy(*_a):
        raise PermissionError(errno.EACCES, "used by another process")

    monkeypatch.setattr(dc.os, "link", busy)
    with pytest.raises(PermissionError):
        dc._publish(src, dst)  # never a direct write into the root for this
    assert not dst.exists() and src.exists()

    def other_volume(*_a):
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(dc.os, "link", other_volume)
    assert dc._publish(src, dst) == ""
    assert dst.read_bytes() == b"bytes\n" and not src.exists()


def test_a_copy_that_fails_part_way_leaves_no_partial_file(tmp_path, monkeypatch):
    src = tmp_path / "src.bin"
    src.write_bytes(b"0123456789" * 1000)

    def disk_full(inp, out, _length=0):
        out.write(inp.read(100))
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(dc.shutil, "copyfileobj", disk_full)
    dst = tmp_path / "out" / "dst.bin"
    with pytest.raises(OSError):
        dc._copy_new(str(src), dst)
    assert not dst.exists()

    # The fallback when a hard link is not possible: the staging copy stays, nothing lands.
    def no_links(*_a):
        raise OSError(1, "hard links not supported")

    monkeypatch.setattr(dc.os, "link", no_links)
    with pytest.raises(OSError):
        dc._publish(src, dst)
    assert not dst.exists() and src.read_bytes() == b"0123456789" * 1000


def test_outputs_never_land_inside_the_root_except_logs(world):
    t, root = world["tmp"], world["root"]
    assert _census(world) == 0
    assert dc.main(["inventory", "--root", str(root), "--out", str(root / "data" / "i.json")]) == 2
    assert dc.main(["inventory", "--root", str(root), "--out", str(root / "_logs" / "i.json")]) == 0
    args = ["plan", "--census", str(t / "c.json"), "--inventory", str(root / "_logs" / "i.json")]
    assert dc.main([*args, "--out", str(root / "p.json")]) == 2
    assert dc.main([*args, "--out", str(root / "_logs" / "p.json")]) == 0


# ---------------------------------------------------------------- inventory and bytecheck


def test_no_output_goes_inside_the_root_while_its_logs_folder_is_a_link(world, tmp_path):
    # However the output is spelled: through the root, or through another name for it.
    root = world["root"]
    before = (root / "data/x.csv").read_bytes()
    shutil.rmtree(root / "_logs")
    _symlink_or_skip(root / "_logs", root / "data", is_dir=True)
    alias = tmp_path / "alias"
    _symlink_or_skip(alias, root, is_dir=True)
    for out in (alias / "_logs" / "x.csv", root / "_logs" / "i.json"):
        assert dc.main(["inventory", "--root", str(root), "--out", str(out)]) == 2
    assert (root / "data/x.csv").read_bytes() == before
    assert not (root / "data" / "i.json").exists()


def test_the_same_root_spelled_two_ways_is_the_same_root():
    assert dc.same_path("\\\\?\\C:\\swe-data", "C:\\swe-data")
    assert dc.same_path("\\\\?\\UNC\\srv\\share\\r", "\\\\srv\\share\\r")
    assert not dc.same_path("\\\\?\\C:\\swe-data", "C:\\other")


def test_only_the_two_extended_forms_are_spelled_the_ordinary_way(world, tmp_path, monkeypatch):
    # Without its prefix, a volume GUID or GLOBALROOT path reads as a relative one, and the
    # checks would compare the wrong place.
    assert dc._plain("\\\\?\\C:\\swe-data\\x") == "C:\\swe-data\\x"
    assert dc._plain("\\\\?\\UNC\\srv\\share\\x") == "\\\\srv\\share\\x"
    assert dc._plain("\\\\?\\unc\\srv\\share\\x") == "\\\\srv\\share\\x"
    guid = "\\\\?\\Volume{01234567-89ab-cdef-0123-456789abcdef}\\swe-data\\data\\i.json"
    for odd in (
        guid,
        "\\\\?\\GLOBALROOT\\Device\\HarddiskVolume3\\swe-data\\data\\i.json",
        "\\\\.\\C:\\swe-data\\data\\i.json",
        "\\\\?\\C:",
    ):
        with pytest.raises(dc.ToolError):
            dc._plain(odd)
    cwd = tmp_path / "cwd"  # where the stripped path would have landed, as a relative one
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    assert dc.main(["inventory", "--root", str(world["root"]), "--out", guid]) == 2
    assert list(cwd.iterdir()) == []


@pytest.mark.parametrize("where", ["_logs", "_logs/sub", "_logs, through another name"])
def test_no_output_goes_through_a_link_under_the_root_to_somewhere_else(world, tmp_path, where):
    # A link under the root that leads outside it: an output there would replace a file of
    # someone else's, instead of landing in the root's own _logs/.
    root = world["root"]
    outside = tmp_path / "someone-else"
    outside.mkdir()
    (outside / "i.json").write_bytes(b"their bytes\n")
    if where == "_logs/sub":
        _symlink_or_skip(root / "_logs" / "sub", outside, is_dir=True)
        base = root / "_logs" / "sub"
    else:
        shutil.rmtree(root / "_logs")
        _symlink_or_skip(root / "_logs", outside, is_dir=True)
        base = root / "_logs"
        if where != "_logs":
            alias = tmp_path / "alias"
            _symlink_or_skip(alias, root, is_dir=True)
            base = alias / "_logs"
    for out in (base / "i.json", base / "new.json"):
        assert dc.main(["inventory", "--root", str(root), "--out", str(out)]) == 2
    assert (outside / "i.json").read_bytes() == b"their bytes\n"
    assert sorted(p.name for p in outside.iterdir()) == ["i.json"]


def test_no_output_reaches_the_root_through_a_side_door_while_its_logs_is_a_link(world, tmp_path):
    # A link from outside straight into data/, while _logs is a link to data/ too: by its
    # resolved path the output would sit "inside _logs".
    root = world["root"]
    before = (root / "data/x.csv").read_bytes()
    shutil.rmtree(root / "_logs")
    _symlink_or_skip(root / "_logs", root / "data", is_dir=True)
    side = tmp_path / "side-door"
    _symlink_or_skip(side, root / "data", is_dir=True)
    assert dc.main(["inventory", "--root", str(root), "--out", str(side / "x.csv")]) == 2
    assert (root / "data/x.csv").read_bytes() == before


@pytest.mark.parametrize("alias_to", ["_logs", "_logs/deeper"])
def test_no_output_goes_through_a_link_in_the_root_reached_by_another_name(
    world, tmp_path, alias_to
):
    # Another name for _logs (or a folder in it), and a link in there that leads out: no
    # part of the spelled path is the root itself, but the link still lives inside it.
    root = world["root"]
    outside = tmp_path / "someone-else"
    outside.mkdir()
    (outside / "i.json").write_bytes(b"their bytes\n")
    (root / alias_to).mkdir(parents=True, exist_ok=True)
    _symlink_or_skip(root / alias_to / "sub", outside, is_dir=True)
    alias = tmp_path / "alias"
    _symlink_or_skip(alias, root / alias_to, is_dir=True)
    for out in (alias / "sub" / "i.json", alias / "sub" / "new.json"):
        assert dc.main(["inventory", "--root", str(root), "--out", str(out)]) == 2
    assert (outside / "i.json").read_bytes() == b"their bytes\n"
    assert sorted(p.name for p in outside.iterdir()) == ["i.json"]


@pytest.mark.parametrize(
    "hops", ["a link to a link in the root", "two links, then one in the root"]
)
def test_no_output_goes_through_a_link_in_the_root_that_another_link_leads_to(
    world, tmp_path, hops
):
    # The link in the root is never part of the spelled path, only of where another
    # link leads: the OS follows it all the same.
    root = world["root"]
    outside = tmp_path / "someone-else"
    outside.mkdir()
    (outside / "i.json").write_bytes(b"their bytes\n")
    _symlink_or_skip(root / "_logs" / "sub", outside, is_dir=True)
    alias = tmp_path / "logs-sub"
    _symlink_or_skip(alias, root / "_logs" / "sub", is_dir=True)
    if hops.startswith("two"):
        first = tmp_path / "first"
        _symlink_or_skip(first, alias, is_dir=True)
        alias = first
    for out in (alias / "i.json", alias / "new.json"):
        assert dc.main(["inventory", "--root", str(root), "--out", str(out)]) == 2
    assert (outside / "i.json").read_bytes() == b"their bytes\n"
    assert sorted(p.name for p in outside.iterdir()) == ["i.json"]


def test_an_output_under_a_volume_mounted_in_a_folder_is_allowed(world, tmp_path, monkeypatch):
    # Windows marks a volume mounted in a folder with the junction tag, and readlink gives
    # its \\\\?\\Volume{...} name: that folder is the volume's top, not a link elsewhere.
    real = tmp_path / "second-disk"
    (real / "d33").mkdir(parents=True)
    mnt = tmp_path / "mnt"
    _symlink_or_skip(mnt, real, is_dir=True)
    guid = "\\\\?\\Volume{0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0}\\"
    real_readlink = os.readlink

    def readlink(p, *a, **k):
        return guid if os.path.abspath(p) == str(mnt) else real_readlink(p, *a, **k)

    monkeypatch.setattr(dc.os, "readlink", readlink)
    out = mnt / "d33" / "i.json"
    assert dc.main(["inventory", "--root", str(world["root"]), "--out", str(out)]) == 0
    assert (real / "d33" / "i.json").is_file()


@pytest.mark.parametrize("target", ["a folder inside a volume", "GLOBALROOT"])
def test_a_link_to_a_place_inside_a_volume_is_refused(world, tmp_path, monkeypatch, target):
    # Only a volume's own top is walked past. A link to a folder inside a volume, or to a
    # GLOBALROOT name, cannot be followed here, so it is refused: here it hides a link in
    # the root that leads out.
    root = world["root"]
    outside = tmp_path / "someone-else"
    outside.mkdir()
    (outside / "i.json").write_bytes(b"their bytes\n")
    _symlink_or_skip(root / "_logs" / "sub", outside, is_dir=True)
    alias = tmp_path / "alias"
    _symlink_or_skip(alias, root / "_logs" / "sub", is_dir=True)
    raw = {
        "a folder inside a volume": "\\\\?\\Volume{0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0}\\r\\_logs\\sub",
        "GLOBALROOT": "\\\\?\\GLOBALROOT\\Device\\HarddiskVolume3\\r\\_logs\\sub",
    }[target]
    real_readlink = os.readlink

    def readlink(p, *a, **k):
        return raw if os.path.abspath(p) == str(alias) else real_readlink(p, *a, **k)

    monkeypatch.setattr(dc.os, "readlink", readlink)
    assert dc.main(["inventory", "--root", str(root), "--out", str(alias / "i.json")]) == 2
    assert (outside / "i.json").read_bytes() == b"their bytes\n"


def test_a_loop_of_links_on_the_way_to_an_output_is_refused(world, tmp_path, capsys):
    one, two = tmp_path / "one", tmp_path / "two"
    _symlink_or_skip(one, two, is_dir=True)
    _symlink_or_skip(two, one, is_dir=True)
    assert dc.main(["inventory", "--root", str(world["root"]), "--out", str(one / "i.json")]) == 2
    assert "links on the way" in capsys.readouterr().err


@pytest.mark.parametrize("where", ["in the root's data", "outside the root"])
def test_no_output_path_has_a_dotdot_after_a_link(world, tmp_path, where):
    # Linux takes lnk/.. as the folder above where the link leads; the tool writes by name,
    # to the folder the link sits in. A path that names two places is refused.
    if where == "outside the root" and os.name == "nt":
        pytest.skip("Windows takes '..' by name, as the tool does: one place")
    root = world["root"]
    deep = tmp_path / "elsewhere" / "deep"
    deep.mkdir(parents=True)
    if where == "in the root's data":
        base, name = root / "data", "x.csv"
    else:
        base, name = tmp_path / "mine", "i.json"
        base.mkdir()
        (base / name).write_bytes(b"mine\n")
    before = (base / name).read_bytes()
    _symlink_or_skip(base / "lnk", deep, is_dir=True)
    out = str(base / "lnk") + os.sep + ".." + os.sep + name
    assert dc.main(["inventory", "--root", str(root), "--out", out]) == 2
    assert (base / name).read_bytes() == before
    assert not (tmp_path / "elsewhere" / name).exists()


def test_the_copy_log_is_never_the_plan(tmp_path, monkeypatch):
    # Its lines would be appended to the plan, and every later command would fail to load it.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.file("prices.csv", d.folder("data", "areaA"), b"drive only\n")
    w = _one_area(tmp_path, monkeypatch, d)
    _plan(w)
    t = w["tmp"]
    before = (t / "p.json").read_bytes()
    link = tmp_path / "t-link"
    _symlink_or_skip(link, t, is_dir=True)
    for log in (link / "p.json", t / "p.json"):
        assert _copy(w, "--log", str(log)) == 0  # the log is a new file beside it
    assert (t / "p.json").read_bytes() == before
    assert len(list(t.glob("p-*.jsonl"))) == 1  # the first run's; the second had nothing to do


def test_no_output_is_one_of_its_own_inputs(world):
    # The plan written over its census or inventory, the census over its areas file.
    t = world["tmp"]
    _plan(world)
    before = {n: (t / n).read_bytes() for n in ("c.json", "i.json")}
    areas = world["areas"].read_bytes()
    base = ["plan", "--census", str(t / "c.json"), "--inventory", str(t / "i.json")]
    assert dc.main([*base, "--out", str(t / "c.json")]) == 2
    assert dc.main([*base, "--out", str(t / "p2.json"), "--ledger", str(t / "i.json")]) == 2
    about = t / "about.json"  # rclone about's answer, which the plan's summary reads
    about.write_text('{"free": 1000}', encoding="utf-8")
    assert dc.main([*base, "--out", str(about), "--about", str(about)]) == 2
    assert about.read_text(encoding="utf-8") == '{"free": 1000}'
    census = ["census", "--remote", "fake:", "--areas", str(world["areas"])]
    assert dc.main([*census, "--out", str(world["areas"])]) == 2
    # bytecheck's ledger, p_ledger.csv, naming the inventory it reads
    shutil.copyfile(t / "i.json", t / "p_ledger.csv")
    args = ["bytecheck", "--plan", str(t / "p.json"), "--inventory", str(t / "p_ledger.csv")]
    assert dc.main([*args, "--root", str(world["root"]), "--remote", "fake:"]) == 2
    assert (t / "p_ledger.csv").read_bytes() == before["i.json"]
    assert {n: (t / n).read_bytes() for n in ("c.json", "i.json")} == before
    assert world["areas"].read_bytes() == areas and not (t / "p2.json").exists()


def test_two_outputs_that_name_one_file_are_refused(world, tmp_path):
    # --out and --ledger as the same file, directly or through a link: the ledger would
    # be written and then silently replaced by the plan.
    t = world["tmp"]
    assert dc.main(["inventory", "--root", str(world["root"]), "--out", str(t / "i.json")]) == 0
    assert _census(world) == 0
    same = t / "same"
    same.mkdir()
    link = tmp_path / "same-link"
    _symlink_or_skip(link, same, is_dir=True)
    base = ["plan", "--census", str(t / "c.json"), "--inventory", str(t / "i.json")]
    for ledger in (same / "p.json", link / "p.json"):
        assert dc.main([*base, "--out", str(same / "p.json"), "--ledger", str(ledger)]) == 2
    assert list(same.iterdir()) == []


def test_extended_length_paths_are_compared_the_ordinary_way():
    assert dc._plain("\\\\?\\C:\\swe-data\\data\\x.csv") == "C:\\swe-data\\data\\x.csv"
    assert dc._plain("\\\\?\\UNC\\server\\share\\x") == "\\\\server\\share\\x"
    assert dc._plain("/home/x") == "/home/x"


@pytest.mark.skipif(os.name != "nt", reason="extended-length paths are Windows's")
def test_an_extended_length_path_into_the_root_is_refused(world):
    root = world["root"]
    before = (root / "data/x.csv").read_bytes()
    out = "\\\\?\\" + str(root / "data" / "x.csv")
    assert dc.main(["inventory", "--root", str(root), "--out", out]) == 2
    assert (root / "data/x.csv").read_bytes() == before


@pytest.mark.parametrize("ending", ["settled", "another inventory", "changed on Drive"])
def test_bytecheck_removes_the_temporary_folder_it_made(tmp_path, monkeypatch, ending):
    # With no --tmp it makes its own, and removes it however the run ends.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("f.csv", "areaA", b"no sha-256\n", sha=False)
    w = _one_area(tmp_path, monkeypatch, d, {"data/twin.csv": b"no sha-256\n"})
    assert _by_id(_plan(w))[oid]["class"] == "needs-byte-check"
    systmp = tmp_path / "systmp"
    systmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(systmp))
    t = w["tmp"]
    inv, expect = t / "i.json", 0
    if ending == "another inventory":
        doc = json.loads(inv.read_text(encoding="utf-8"))
        doc["generated"] = "another run"
        inv = t / "i2.json"
        inv.write_text(json.dumps(doc), encoding="utf-8")
        expect = 2
    elif ending == "changed on Drive":
        _drift(d, w, oid, "renamed to config")
        expect = 3
    args = ["bytecheck", "--plan", str(t / "p.json"), "--inventory", str(inv)]
    assert dc.main([*args, "--root", str(w["root"]), "--remote", "fake:"]) == expect
    assert list(systmp.iterdir()) == []


def test_bytecheck_keeps_a_temporary_folder_it_did_not_make(world):
    _plan(world)
    (world["tmp"] / "bc").mkdir()  # the operator's own, empty
    _bytecheck(world)
    assert (world["tmp"] / "bc").is_dir()


def test_inventory_never_reads_a_credential_file(world, monkeypatch):
    seen = []
    real = dc.hash_file

    def spy(path):
        seen.append(str(path))
        return real(path)

    mirror = world["root"] / "backup" / "mirror.git" / "config"  # a bare mirror's config
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(b"[remote]\n")
    monkeypatch.setattr(dc, "hash_file", spy)
    doc = dc.inventory(world["root"])
    assert not any("credential" in s or s.endswith("config") for s in seen)
    for name in ("flex_credentials.json", "mirror.git/config"):
        cred = next(f for f in doc["files"] if f["path"].endswith(name))
        assert cred["excluded"] and "sha256" not in cred
    assert not any(f["path"].startswith("_logs/") for f in doc["files"])
    dc.write_sums(world["root"])
    assert "mirror.git" not in (world["root"] / dc.SUMS).read_text(encoding="utf-8")


def test_bytecheck_settles_by_download_and_never_trusts_a_missing_hash(world):
    _plan(world)
    rows, ids = _by_id(_bytecheck(world)), world["ids"]
    assert rows[ids["nosha"]]["class"] == "redundant"
    assert rows[ids["nosha"]]["twin"] == "data/nosha_twin.csv"
    # Drive's MD5 said "same as the twin"; the bytes say otherwise.
    assert rows[ids["lying"]]["class"] == "unresolved" and rows[ids["lying"]]["dest"] == ""
    assert not (world["tmp"] / "bc").exists()
    for key in ("cred", "rclone_conf", "gitcfg"):
        assert ids[key] not in _fetched(world)


def test_bytecheck_compares_sha256_not_just_size_and_md5(tmp_path, monkeypatch):
    """The root lists this object's size and MD5 with another SHA-256: not a twin."""
    body = b"bytes without a listed sha\n"
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("f.csv", "areaA", body, sha=False)
    w = _one_area(tmp_path, monkeypatch, d, {"data/f.csv": body})
    t = w["tmp"]
    assert _census(w) == 0
    inv = dc.inventory(w["root"])
    entry = next(f for f in inv["files"] if f["path"] == "data/f.csv")
    entry["sha256"] = "f" * 64  # same size and MD5, another SHA-256
    (t / "i.json").write_text(json.dumps(inv), encoding="utf-8")
    args = ["plan", "--census", str(t / "c.json"), "--inventory", str(t / "i.json")]
    assert dc.main([*args, "--out", str(t / "p.json")]) == 0
    assert _by_id(_bytecheck(w))[oid]["class"] == "copy"


def test_bytecheck_refuses_a_temporary_folder_inside_the_root(world):
    t = world["tmp"]
    _plan(world)
    args = ["bytecheck", "--plan", str(t / "p.json"), "--inventory", str(t / "i.json")]
    args += ["--root", str(world["root"]), "--remote", "fake:", "--tmp", str(world["root"] / "tmp")]
    assert dc.main(args) == 2


# ---------------------------------------------------------------- copy and verify


def test_bytecheck_lists_an_object_it_cannot_download_and_carries_on(world, monkeypatch):
    _plan(world)
    ids = world["ids"]
    monkeypatch.setenv("FAKE_FAIL_IDS", ids["lying"])  # the first one it tries
    rows = _by_id(_bytecheck(world))
    assert rows[ids["lying"]]["class"] == "unresolved"
    assert "download failed" in rows[ids["lying"]]["reason"]
    assert rows[ids["nosha"]]["class"] == "redundant"  # settled, not stuck behind it
    monkeypatch.delenv("FAKE_FAIL_IDS")
    assert _copy(world) == 0


def test_bytecheck_hands_rclone_an_absolute_temporary_folder(world, monkeypatch):
    _plan(world)
    t = world["tmp"]
    monkeypatch.chdir(t)
    args = ["bytecheck", "--plan", str(t / "p.json"), "--inventory", str(t / "i.json")]
    assert dc.main([*args, "--root", str(world["root"]), "--remote", "fake:", "--tmp", "bc"]) == 0
    rows = _by_id(json.loads((t / "p.json").read_text(encoding="utf-8")))
    assert rows[world["ids"]["nosha"]]["class"] == "redundant"  # downloaded, not refused


def test_verify_fails_on_a_pending_byte_check_alone(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    body = b"no sha on drive\n"
    oid = d.file("f.csv", "areaA", body, sha=False)
    w = _one_area(tmp_path, monkeypatch, d, {"data/f.csv": body})  # its MD5 is not unique
    rows = _by_id(_plan(w))
    assert rows[oid]["class"] == "needs-byte-check"
    assert not [r for r in rows.values() if r["class"] == "copy"]  # nothing else to fail on
    assert _verify(w) == 1


def test_copy_and_verify_refuse_while_byte_checks_are_pending(world):
    _plan(world)
    assert _copy(world) == 2
    assert _verify(world) == 1
    assert _fetched(world) == []


def test_copy_brings_everything_home_and_overwrites_nothing(world):
    root = world["root"]
    _plan(world)
    plan = _bytecheck(world)
    before = _root_hashes(root)
    assert _copy(world) == 0
    after = _root_hashes(root)
    assert all(after[k] == v for k, v in before.items())  # nothing existing changed
    copies = [r for r in plan["rows"] if r["class"] == "copy"]
    assert set(after) - set(before) == {r["dest"] for r in copies}
    local = root / "data_archive/drive-legacy/A/data/conflict.csv"
    assert local.read_bytes() == b"LOCAL DIFFERENT\n"
    drive = root / f"data_archive/drive-legacy/A/_conflicts/{world['ids']['conflict']}/conflict.csv"
    assert drive.read_bytes() == b"DRIVE VERSION\n"
    assert not (root.parent / (root.name + dc.STAGING_SUFFIX)).exists()  # staging cleaned up
    assert _verify(world) == 0
    n = len(_fetched(world))
    assert _copy(world) == 0  # a rerun finds everything done
    assert len(_fetched(world)) == n


def test_a_second_round_after_copying_plans_nothing_new(world):
    _plan(world)
    _bytecheck(world)
    assert _copy(world) == 0
    first = _by_id(json.loads((world["tmp"] / "p.json").read_text(encoding="utf-8")))
    _plan(world)
    second = _by_id(_bytecheck(world))
    assert [r for r in second.values() if r["class"] in ("copy", "needs-byte-check")] == []
    for oid, r in first.items():
        if r["class"] in ("copy", "duplicate"):
            assert second[oid]["class"] == "redundant", (r["path"], second[oid])
    assert not [r for r in second.values() if "no free destination" in r["reason"]]


def test_copy_stops_before_copying_when_a_destination_holds_other_bytes(world):
    root = world["root"]
    _plan(world)
    plan = _bytecheck(world)
    row = next(r for r in plan["rows"] if r["id"] == world["ids"]["new"])
    squatter = root / row["dest"]
    squatter.parent.mkdir(parents=True, exist_ok=True)
    squatter.write_bytes(b"someone else's bytes\n")
    before = _fetched(world)  # bytecheck's own downloads
    assert _copy(world) == 3
    assert squatter.read_bytes() == b"someone else's bytes\n"
    assert _fetched(world) == before  # nothing was fetched


def test_copy_never_replaces_a_file_that_appears_mid_run(world, monkeypatch):
    root = world["root"]
    _plan(world)
    plan = _bytecheck(world)
    last = [r for r in plan["rows"] if r["class"] == "copy"][-1]  # --batch 1: fetched last
    squat = root / last["dest"]
    monkeypatch.setenv("FAKE_SQUAT", str(squat))
    assert _copy(world, "--batch", "1", "--jobs", "1") == 3
    assert squat.read_bytes() == b"appeared mid-run\n"


def test_copy_publishes_only_what_matches_drive_sha256(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.file("f.csv", "areaA", b"listed with the wrong sha256\n", sha256="0" * 64)
    w = _one_area(tmp_path, monkeypatch, d)
    plan = _plan(w)
    assert _copy(w) == 3
    assert not (w["root"] / plan["rows"][0]["dest"]).exists()  # never published


def test_one_undownloadable_object_does_not_block_its_batch(world, monkeypatch):
    root = world["root"]
    _plan(world)
    plan = _bytecheck(world)
    blocked = world["ids"]["new"]
    monkeypatch.setenv("FAKE_FAIL_IDS", blocked)
    assert _copy(world) == 4
    for r in plan["rows"]:
        if r["class"] == "copy" and r["id"] != blocked:
            assert (root / r["dest"]).is_file(), r["dest"]
    assert any("cannotDownloadAbusiveFile" in line for line in _copy_log_lines(world))


def test_an_interrupted_copy_resumes_without_copying_twice(world, monkeypatch):
    t = world["tmp"]
    _plan(world)
    _bytecheck(world)
    budget = t / "budget"
    budget.write_text("2", encoding="utf-8")
    monkeypatch.setenv("FAKE_BUDGET", str(budget))
    base = len(_fetched(world))  # bytecheck's own downloads
    assert _copy(world, "--batch", "1", "--jobs", "1") == 4
    assert len(_fetched(world)) == base + 2
    monkeypatch.delenv("FAKE_BUDGET")
    assert _copy(world, "--batch", "1", "--jobs", "1") == 0
    fetched = _fetched(world)[base:]
    assert len(fetched) == len(set(fetched))  # no object fetched twice
    assert _verify(world) == 0


def test_parallel_batches_copy_each_object_once(world):
    _plan(world)
    plan = _bytecheck(world)
    base = len(_fetched(world))  # bytecheck's own downloads
    assert _copy(world, "--batch", "1", "--jobs", "4") == 0
    copies = sorted(r["id"] for r in plan["rows"] if r["class"] == "copy")
    assert sorted(_fetched(world)[base:]) == copies
    assert _verify(world) == 0


def test_long_paths_come_home(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    parent = "areaA"
    for i in range(8):
        parent = d.folder(f"{i}" + "n" * 39, parent)
    d.file("deep.csv", parent, b"deep\n")
    w = _one_area(tmp_path, monkeypatch, d)
    plan = _plan(w)
    row = next(r for r in plan["rows"] if r["class"] == "copy")
    assert len(str(w["root"] / row["dest"])) > 260
    assert _copy(w) == 0 and _verify(w) == 0


def test_copy_refuses_a_destination_outside_the_legacy_folder(world):
    t = world["tmp"]
    plan = _plan(world)
    for r in plan["rows"]:
        if r["class"] == "needs-byte-check":
            r["class"] = "unresolved"
    next(r for r in plan["rows"] if r["class"] == "copy")["dest"] = "data/bloomberg/sp500_ohlcv.csv"
    (t / "p.json").write_text(json.dumps(plan), encoding="utf-8")
    assert _copy(world) == 2


def _drift(d: FakeDrive, w: dict, oid: str, change: str) -> None:
    """Change one object on the fake Drive after the plan was made."""
    objs = {o["id"]: o for o in d.objects}
    if change == "renamed to config":
        objs[oid]["name"] = "config"
    elif change == "its folder renamed secrets":
        objs[objs[oid]["parents"][0]]["name"] = "secrets"
    elif change == "moved into tokens/":
        objs[oid]["parents"] = [d.folder("tokens", "areaA")]
    elif change == "also filed under secrets/":  # its first path stays the same
        objs[oid]["parents"] = [objs[oid]["parents"][0], d.folder("secrets", "areaA")]
    elif change == "moved, harmlessly":
        objs[oid]["parents"] = [d.folder("elsewhere", "areaA")]
    elif change == "removed":
        d.objects.remove(objs[oid])
    elif change == "edited in place":  # same name and folder, other bytes
        new = bytes.fromhex(d.content[oid]) + b"edited on Drive\n"
        objs[oid]["size"] = str(len(new))
        objs[oid]["md5Checksum"] = hashlib.md5(new).hexdigest()
        if "sha256Checksum" in objs[oid]:
            objs[oid]["sha256Checksum"] = hashlib.sha256(new).hexdigest()
        d.content[oid] = new.hex()
    d.save(w["tmp"] / "drive.json")


DRIFTS = [
    "renamed to config",
    "its folder renamed secrets",
    "moved into tokens/",
    "also filed under secrets/",
    "moved, harmlessly",
    "removed",
    "edited in place",
]


@pytest.mark.parametrize("change", DRIFTS)
def test_copy_fetches_nothing_that_changed_on_drive_since_the_plan(
    tmp_path, monkeypatch, capsys, change
):
    # The plan is a snapshot: a file renamed to a credential-shaped name, or moved under
    # one, after it was made must never be fetched on the plan's word.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("prices.csv", d.folder("data", "areaA"), b"drive only\n")
    w = _one_area(tmp_path, monkeypatch, d)
    assert _by_id(_plan(w))[oid]["class"] == "copy"
    capsys.readouterr()
    _drift(d, w, oid, change)
    assert _copy(w) == 3
    assert _fetched(w) == [] and not (w["root"] / "data_archive").exists()
    said = {  # what the operator is told
        "renamed to config": "credential-shaped",
        "its folder renamed secrets": "credential-shaped",
        "moved into tokens/": "credential-shaped",
        "also filed under secrets/": "credential-shaped",
        "moved, harmlessly": "now at A/elsewhere/prices.csv",
        "removed": "gone from the area",
        "edited in place": "edited in place",
    }[change]
    assert f"CHANGED  A/data/prices.csv: {said}" in capsys.readouterr().out


@pytest.mark.parametrize("change", DRIFTS)
def test_bytecheck_fetches_nothing_that_changed_on_drive_since_the_plan(
    tmp_path, monkeypatch, change
):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("prices.csv", d.folder("data", "areaA"), b"no sha-256\n", sha=False)
    w = _one_area(tmp_path, monkeypatch, d, {"data/twin.csv": b"no sha-256\n"})
    assert _by_id(_plan(w))[oid]["class"] == "needs-byte-check"  # its MD5 is not unique
    _drift(d, w, oid, change)
    t = w["tmp"]
    args = ["bytecheck", "--plan", str(t / "p.json"), "--inventory", str(t / "i.json")]
    args += ["--root", str(w["root"]), "--remote", "fake:", "--tmp", str(t / "bc")]
    assert dc.main(args) == 3
    assert _fetched(w) == []


@pytest.mark.parametrize("new_name", ["config", "prices-renamed.csv"])
def test_copy_publishes_nothing_that_changed_on_drive_while_it_ran(tmp_path, monkeypatch, new_name):
    # Renamed after the first census, while its bytes were on the way: the census after
    # the downloads keeps it out of the root, and the unchanged file still comes home.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    data = d.folder("data", "areaA")
    oid = d.file("prices.csv", data, b"drive only\n")
    other = d.file("volumes.csv", data, b"also drive only\n")
    w = _one_area(tmp_path, monkeypatch, d)
    rows = _by_id(_plan(w))
    monkeypatch.setenv("FAKE_RENAME_AFTER_FETCH", f"{oid}|{new_name}")
    assert _copy(w) == 3
    assert oid in _fetched(w)  # fetched before the change could be seen
    assert not (w["root"] / rows[oid]["dest"]).exists()  # but never published
    assert (w["root"] / rows[other]["dest"]).read_bytes() == b"also drive only\n"
    staging = dc._staging(w["root"])
    assert not staging.exists() or not any(p.is_file() for p in staging.rglob("*"))


@pytest.mark.parametrize("when", ["before", "after"])
def test_copy_publishes_nothing_edited_on_drive_while_it_ran(tmp_path, monkeypatch, when):
    # Its path unchanged. Edited just before its download, new bytes arrive (a mismatch);
    # just after, the plan's bytes arrive, but Drive holds others now. Neither is kept.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("prices.csv", d.folder("data", "areaA"), b"drive only\n")
    w = _one_area(tmp_path, monkeypatch, d)
    rows = _by_id(_plan(w))
    monkeypatch.setenv("FAKE_EDIT_ON_FETCH", f"{oid}|{when}")
    assert _copy(w) == 3
    assert oid in _fetched(w) and not (w["root"] / rows[oid]["dest"]).exists()
    staging = dc._staging(w["root"])
    assert not staging.exists() or not any(p.is_file() for p in staging.rglob("*"))


@pytest.mark.parametrize("stop", ["the log is locked", "interrupted"])
def test_a_stop_while_publishing_leaves_no_changed_download(tmp_path, monkeypatch, stop):
    # a.csv publishes first; b.csv was renamed to config while the copy ran. Whatever
    # stops the publishing, b.csv's download is already gone.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    data = d.folder("data", "areaA")
    d.file("a.csv", data, b"published first\n")
    oid = d.file("b.csv", data, b"[remote]\n\turl = https://x:token@example\n")
    w = _one_area(tmp_path, monkeypatch, d)
    _plan(w)
    monkeypatch.setenv("FAKE_RENAME_AFTER_FETCH", f"{oid}|config")
    if stop == "the log is locked":
        real_open = open

        def locked(file, mode="r", *a, **k):
            if os.path.basename(str(file)).startswith("p_copy-") and "a" in mode:
                raise PermissionError(errno.EACCES, "held by another program", str(file))
            return real_open(file, mode, *a, **k)

        monkeypatch.setattr(dc, "open", locked, raising=False)
        assert _copy(w) == 4
    else:

        def interrupted(src, dst):
            raise KeyboardInterrupt

        monkeypatch.setattr(dc, "_publish", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _copy(w)
    staging = dc._staging(w["root"])
    left = [p.name for p in staging.rglob("*") if p.is_file()] if staging.exists() else []
    assert oid not in left


def test_copy_keeps_nothing_it_fetched_when_drive_cannot_be_checked_again(tmp_path, monkeypatch):
    # The census after the downloads fails (Drive does not answer, or its totals move):
    # nothing fetched was checked against Drive again, so none of it is kept.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("prices.csv", d.folder("data", "areaA"), b"drive only\n")
    w = _one_area(tmp_path, monkeypatch, d)
    rows = _by_id(_plan(w))
    monkeypatch.setenv("FAKE_EDIT_ON_FETCH", f"{oid}|before")  # other bytes arrive
    real, calls = dc._drifted, []

    def second_census_fails(plan, remote, rows):
        calls.append(1)
        if len(calls) == 2:
            raise dc.ToolError("Drive did not answer")
        return real(plan, remote, rows)

    monkeypatch.setattr(dc, "_drifted", second_census_fails)
    assert _copy(w) == 2
    assert len(calls) == 2 and oid in _fetched(w)
    assert not (w["root"] / rows[oid]["dest"]).exists()
    staging = dc._staging(w["root"])
    assert not staging.exists() or not any(p.is_file() for p in staging.rglob("*"))


def test_copy_keeps_no_download_of_what_changed_on_drive_even_if_its_bytes_differ(
    tmp_path, monkeypatch
):
    # Renamed to config with new bytes while the copy ran: a mismatch is normally kept
    # for a look, but not one that changed on Drive. It may be a credential now.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("prices.csv", d.folder("data", "areaA"), b"drive only\n")
    w = _one_area(tmp_path, monkeypatch, d)
    rows = _by_id(_plan(w))
    d.content[oid] = b"[remote]\n\turl = https://x:token@example\n".hex()
    d.save(w["tmp"] / "drive.json")
    monkeypatch.setenv("FAKE_RENAME_AFTER_FETCH", f"{oid}|config")
    assert _copy(w) == 3
    assert oid in _fetched(w) and not (w["root"] / rows[oid]["dest"]).exists()
    staging = dc._staging(w["root"])
    assert not staging.exists() or not any(p.is_file() for p in staging.rglob("*"))


def test_bytecheck_keeps_no_verdict_for_what_changed_on_drive_while_it_ran(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("prices.csv", d.folder("data", "areaA"), b"no sha-256\n", sha=False)
    w = _one_area(tmp_path, monkeypatch, d, {"data/twin.csv": b"no sha-256\n"})
    assert _by_id(_plan(w))[oid]["class"] == "needs-byte-check"
    t = w["tmp"]
    before = (t / "p.json").read_bytes()
    monkeypatch.setenv("FAKE_RENAME_AFTER_FETCH", f"{oid}|config")
    args = ["bytecheck", "--plan", str(t / "p.json"), "--inventory", str(t / "i.json")]
    args += ["--root", str(w["root"]), "--remote", "fake:", "--tmp", str(t / "bc")]
    assert dc.main(args) == 3
    assert (t / "p.json").read_bytes() == before  # no verdict and no hash kept


def test_copy_refuses_a_plan_made_for_another_root(world, tmp_path):
    _plan(world)
    other = tmp_path / "other-root"
    other.mkdir()
    args = [
        "copy",
        "--plan",
        str(world["tmp"] / "p.json"),
        "--root",
        str(other),
        "--remote",
        "fake:",
    ]
    assert dc.main(args) == 2


def test_a_staging_name_that_cannot_be_removed_is_noted_not_fatal(world, monkeypatch, capsys):
    _plan(world)
    _bytecheck(world)
    real = os.remove

    def remove(path, *a, **k):
        if dc.STAGING_SUFFIX in str(path):
            raise PermissionError(errno.EACCES, "held by another program", str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(dc.os, "remove", remove)
    assert _copy(world) == 0
    assert "NOTE" in capsys.readouterr().out
    monkeypatch.setattr(dc.os, "remove", real)
    assert _verify(world) == 0


def test_documents_of_an_older_schema_are_refused(world):
    _plan(world)
    t = world["tmp"]
    for name in ("p.json", "i.json"):
        doc = json.loads((t / name).read_text(encoding="utf-8"))
        doc["schema"] = dc.SCHEMA - 1
        (t / name).write_text(json.dumps(doc), encoding="utf-8")
    assert _copy(world) == 2 and _verify(world) == 2
    args = ["plan", "--census", str(t / "c.json"), "--inventory", str(t / "i.json")]
    assert dc.main([*args, "--out", str(t / "p2.json")]) == 2
    src = t / "src"
    src.mkdir()
    sweep = [
        "sweep",
        "--source",
        str(src),
        "--root",
        str(world["root"]),
        "--dest",
        "data_archive/x",
    ]
    assert dc.main([*sweep, "--inventory", str(t / "i.json")]) == 2  # an older inventory
    _plan(world)  # fresh documents again; then an older census alone
    doc = json.loads((t / "c.json").read_text(encoding="utf-8"))
    doc["schema"] = dc.SCHEMA - 1
    (t / "c.json").write_text(json.dumps(doc), encoding="utf-8")
    assert dc.main([*args, "--out", str(t / "p3.json")]) == 2
    inv = json.loads((t / "i.json").read_text(encoding="utf-8"))
    inv["schema"] = dc.SCHEMA - 1
    (t / "i.json").write_text(json.dumps(inv), encoding="utf-8")
    bc = ["bytecheck", "--plan", str(t / "p.json"), "--inventory", str(t / "i.json")]
    assert (
        dc.main([*bc, "--root", str(world["root"]), "--remote", "fake:", "--tmp", str(t / "bc")])
        == 2
    )


def test_bytecheck_places_nothing_on_a_link(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    data = d.folder("data", "areaA")
    a = d.file("a.csv", data, b"no sha, md5 twice\n", sha=False)
    d.file("b.csv", data, b"no sha, md5 twice\n", sha=False)
    w = _one_area(tmp_path, monkeypatch, d)
    outside = tmp_path / "outside.csv"
    outside.write_bytes(b"elsewhere\n")
    _symlink_or_skip(w["root"] / "data_archive/drive-legacy/A/data/a.csv", outside)
    _plan(w)
    row = _by_id(_bytecheck(w))[a]
    assert row["class"] == "copy"
    assert row["dest"] == f"data_archive/drive-legacy/A/_conflicts/{a}/a.csv"


def test_copy_refuses_a_link_that_appears_on_the_path_mid_run(tmp_path, monkeypatch):
    w, oid = _new_only_on_drive(tmp_path, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _symlink_or_skip(tmp_path / "probe", elsewhere, is_dir=True)  # can this system link?
    row = _by_id(_plan(w))[oid]
    folder = (w["root"] / row["dest"]).parent
    monkeypatch.setenv("FAKE_SQUAT_LINK", f"{folder}|{elsewhere}")
    assert _copy(w) == 3
    assert list(elsewhere.iterdir()) == []  # nothing published through the link


def test_a_sweep_publish_that_fails_is_a_failure_not_a_crash(sweep_world, monkeypatch, capsys):
    def busy(*_a):
        raise PermissionError(errno.EACCES, "used by another process")

    monkeypatch.setattr(dc.os, "link", busy)
    assert _sweep(sweep_world) == 4  # a rerun resumes
    failed = [line for line in capsys.readouterr().out.splitlines() if "publish failed" in line]
    assert len(failed) == 2  # one locked file does not stop the others being tried
    out = sweep_world["root"] / "data_archive/old"
    assert not [p for p in out.rglob("*") if p.is_file()]  # no file reached the root


def test_a_publish_that_fails_is_a_failure_not_a_crash(world, monkeypatch):
    root = world["root"]
    _plan(world)
    plan = _bytecheck(world)
    before, real_link = _root_hashes(root), os.link

    def busy(*_a):
        raise PermissionError(errno.EACCES, "used by another process")

    monkeypatch.setattr(dc.os, "link", busy)
    assert _copy(world) == 4  # a rerun resumes
    assert _root_hashes(root) == before  # nothing written straight into the root
    log = _copy_log_lines(world)
    copies = [r for r in plan["rows"] if r["class"] == "copy"]
    assert len(log) == len(copies) and all("publish failed" in line for line in log)
    monkeypatch.setattr(dc.os, "link", real_link)
    assert _copy(world) == 0 and _verify(world) == 0


def test_a_staging_folder_linked_into_the_root_is_refused(world):
    root = world["root"]
    _plan(world)
    _bytecheck(world)
    inside = root / "scratch"
    inside.mkdir()
    _symlink_or_skip(root.parent / (root.name + dc.STAGING_SUFFIX), inside, is_dir=True)
    before, fetched = _root_hashes(root), len(_fetched(world))
    assert _copy(world) == 2
    assert _root_hashes(root) == before and len(_fetched(world)) == fetched


def test_an_unexpected_failure_never_exits_as_a_verify_difference(tmp_path, monkeypatch):
    root = tmp_path / "r"
    root.mkdir()
    args = ["inventory", "--root", str(root), "--out", str(tmp_path / "i.json")]

    def disk_gone(_root):
        raise OSError(errno.EIO, "disk went away")

    monkeypatch.setattr(dc, "inventory", disk_gone)
    assert dc.main(args) == 4

    def bug(_root):
        raise KeyError("x")

    monkeypatch.setattr(dc, "inventory", bug)
    assert dc.main(args) == 2


def test_verify_refuses_a_plan_made_for_another_root(world, tmp_path):
    _plan(world)
    _bytecheck(world)
    assert _copy(world) == 0
    other = tmp_path / "other-root"
    shutil.copytree(world["root"], other)  # the same relative paths, a different root
    assert dc.main(["verify", "--plan", str(world["tmp"] / "p.json"), "--root", str(other)]) == 2


@pytest.mark.parametrize("change", ["removed", "changed"])
def test_verify_fails_when_a_root_file_a_drive_object_matched_changes(world, change):
    _plan(world)
    _bytecheck(world)
    assert _copy(world) == 0 and _verify(world) == 0
    twin = world["root"] / "data/x.csv"  # Drive's x.csv is redundant because of it
    if change == "removed":
        twin.unlink()
    else:
        twin.write_bytes(b"x-bytes, refreshed\n")
    assert _verify(world) == 1


# ---------------------------------------------------------------- links and junctions


def _symlink_or_skip(link: Path, target: Path, is_dir: bool = False) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link, target_is_directory=is_dir)
        return
    except (OSError, NotImplementedError) as e:  # Windows without the symlink privilege
        err: Exception = e
    if is_dir and os.name == "nt":  # a junction needs no privilege, and is what a desktop has
        import _winapi

        try:
            _winapi.CreateJunction(str(target), str(link))
            return
        except OSError as e:
            err = e
    pytest.skip(f"links are not available here: {err}")


def _new_only_on_drive(tmp_path, monkeypatch, files=None):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    oid = d.file("new.csv", d.folder("data", "areaA"), b"only on drive\n")
    return _one_area(tmp_path, monkeypatch, d, files), oid


def test_a_link_in_the_root_is_never_a_home_for_drive_bytes(tmp_path, monkeypatch):
    w, oid = _new_only_on_drive(tmp_path, monkeypatch)
    outside = tmp_path / "outside.csv"
    outside.write_bytes(b"only on drive\n")  # the same bytes, outside the root
    link = w["root"] / "data_archive/drive-legacy/A/data/new.csv"
    _symlink_or_skip(link, outside)
    row = _by_id(_plan(w))[oid]
    inv = json.loads((w["tmp"] / "i.json").read_text(encoding="utf-8"))
    assert inv["links"] == ["data_archive/drive-legacy/A/data/new.csv"]
    assert inv["files"] == []
    assert row["class"] == "copy"
    assert row["dest"] == f"data_archive/drive-legacy/A/_conflicts/{oid}/new.csv"
    assert _copy(w) == 0 and _verify(w) == 0
    dest = w["root"] / row["dest"]
    assert not os.path.islink(dest) and dest.read_bytes() == b"only on drive\n"
    assert os.path.islink(link)


def test_copy_and_verify_refuse_a_link_at_a_planned_destination(tmp_path, monkeypatch):
    w, oid = _new_only_on_drive(tmp_path, monkeypatch)
    row = _by_id(_plan(w))[oid]
    outside = tmp_path / "outside.csv"
    outside.write_bytes(b"only on drive\n")
    _symlink_or_skip(w["root"] / row["dest"], outside)  # a link that appeared after the plan
    assert _copy(w) == 3
    assert _verify(w) == 1
    assert _fetched(w) == []


def test_nothing_is_placed_under_a_linked_folder(tmp_path, monkeypatch):
    w, oid = _new_only_on_drive(tmp_path, monkeypatch, {"data/keep.csv": b"keep\n"})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "new.csv").write_bytes(b"only on drive\n")
    _symlink_or_skip(w["root"] / "data_archive/drive-legacy/A", elsewhere, is_dir=True)
    row = _by_id(_plan(w))[oid]
    inv = json.loads((w["tmp"] / "i.json").read_text(encoding="utf-8"))
    assert inv["links"] == ["data_archive/drive-legacy/A"]
    assert [f["path"] for f in inv["files"]] == ["data/keep.csv"]
    assert row["class"] == "unresolved" and "no free destination" in row["reason"]
    assert dc.main(["sums", "--root", str(w["root"])]) == 0
    assert "drive-legacy" not in (w["root"] / dc.SUMS).read_text(encoding="utf-8")


@pytest.mark.parametrize("spelling", ["plain", "prefixed, as native() spells it on Windows"])
@pytest.mark.parametrize("python", ["3.12 (os.path.isjunction)", "3.11 (the reparse tag)"])
def test_the_inventory_never_follows_a_junction(tmp_path, monkeypatch, python, spelling):
    # os.walk follows a Windows junction (os.path.islink says no), so the tool prunes it,
    # on either Python the repository supports. On Windows native() spells every path
    # with \\?\, which os.path.abspath keeps; here a leading // stands in for it.
    if spelling.startswith("prefixed"):
        if os.name == "nt":
            pytest.skip("native() spells paths with \\\\?\\ here already: the plain cases")
        real_native = dc.native
        monkeypatch.setattr(
            dc,
            "native",
            lambda p: real_native(p) if real_native(p).startswith("//") else "/" + real_native(p),
        )
    w, oid = _new_only_on_drive(tmp_path, monkeypatch, {"data/mount/new.csv": b"only on drive\n"})
    mount = w["root"] / "data" / "mount"

    def is_mount(p) -> bool:  # by identity, however the tool spells the path
        return os.path.isdir(p) and os.path.samefile(p, mount)

    if python.startswith("3.12"):
        monkeypatch.setattr(dc.os.path, "isjunction", is_mount, raising=False)
    else:
        monkeypatch.delattr(dc.os.path, "isjunction", raising=False)
        real_lstat = os.lstat

        class Tagged:  # what os.lstat reports for a junction on Windows
            st_reparse_tag = dc.JUNCTION_TAG

            def __init__(self, st):
                self._st = st

            def __getattr__(self, name):
                return getattr(self._st, name)

        def lstat(p, *a, **k):
            st = real_lstat(p, *a, **k)
            return Tagged(st) if is_mount(p) else st

        monkeypatch.setattr(dc.os, "lstat", lstat)
    row = _by_id(_plan(w))[oid]
    inv = json.loads((w["tmp"] / "i.json").read_text(encoding="utf-8"))
    assert inv["links"] == ["data/mount"] and inv["files"] == []
    assert row["class"] == "copy"  # bytes behind a junction are not the root's own


# ---------------------------------------------------------------- sweep


@pytest.fixture
def sweep_world(world, tmp_path):
    src = tmp_path / "old"
    for rel, data in {
        "a/same.csv": b"x-bytes\n",  # already in the root, by bytes
        "a/new.csv": b"only here\n",
        "a/tool.py": b"print('code')\n",
        "a/secret_token.txt": b"hunter2\n",
        "a/empty.flag": b"",
        ".git/HEAD": b"ref\n",
    }.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    inv = tmp_path / "si.json"
    assert dc.main(["inventory", "--root", str(world["root"]), "--out", str(inv)]) == 0
    return {**world, "src": src, "inv": inv}


def _sweep(w, dest="data_archive/old", source=None) -> int:
    args = ["sweep", "--source", str(source or w["src"]), "--root", str(w["root"])]
    return dc.main([*args, "--inventory", str(w["inv"]), "--dest", dest])


def test_sweep_copies_only_the_bytes_the_root_lacks(sweep_world, monkeypatch):
    root = sweep_world["root"]
    seen = []
    real = dc.hash_file

    def spy(path):
        seen.append(str(path))
        return real(path)

    monkeypatch.setattr(dc, "hash_file", spy)
    assert _sweep(sweep_world) == 0
    out = root / "data_archive/old"
    got = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert got == ["a/empty.flag", "a/new.csv"]
    assert (out / "a/new.csv").read_bytes() == b"only here\n"
    assert not any("secret_token" in s for s in seen)
    assert _sweep(sweep_world) == 0  # a rerun copies nothing new
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == got
    assert not (root.parent / (root.name + dc.STAGING_SUFFIX)).exists()  # staging cleaned up


def test_sweep_stops_on_a_destination_with_other_bytes(sweep_world):
    root = sweep_world["root"]
    squat = root / "data_archive/old/a/new.csv"
    squat.parent.mkdir(parents=True)
    squat.write_bytes(b"other bytes\n")
    assert _sweep(sweep_world) == 3
    assert squat.read_bytes() == b"other bytes\n"
    assert not (root / "data_archive/old/a/empty.flag").exists()


@pytest.mark.parametrize("folder", ["gdrive_credentials", "secrets/export", "a link to secrets/"])
def test_sweep_never_reads_under_a_credential_shaped_source(sweep_world, monkeypatch, folder):
    # The name rule applies to the source's own path as well as to the files below it: a
    # file under it would come home under a harmless path, and card 2 would upload it.
    real_folder = sweep_world["tmp"] / ("secrets/held" if folder.startswith("a link") else folder)
    real_folder.mkdir(parents=True)
    (real_folder / "gdrive.json").write_bytes(b'{"refresh_token": "x"}\n')
    src = real_folder
    if folder.startswith("a link"):
        src = sweep_world["tmp"] / "export"  # a harmless name, leading into secrets/
        _symlink_or_skip(src, real_folder, is_dir=True)
    seen = []
    real = dc.hash_file

    def spy(path):
        seen.append(str(path))
        return real(path)

    monkeypatch.setattr(dc, "hash_file", spy)
    assert _sweep(sweep_world, dest="data_archive/rescued", source=src) == 2
    assert not (sweep_world["root"] / "data_archive/rescued").exists()
    assert not any("gdrive.json" in p for p in seen)


def _staged(root):
    staging = root.parent / (root.name + dc.STAGING_SUFFIX)
    return sorted(p for p in staging.rglob("*") if p.is_file()) if staging.exists() else []


def test_sweep_never_puts_a_bad_copy_in_the_root(sweep_world, monkeypatch):
    root = sweep_world["root"]
    real = dc._copy_new

    def corrupting(src, dst):
        real(src, dst)
        with open(dst, "ab") as fh:
            fh.write(b"!")

    monkeypatch.setattr(dc, "_copy_new", corrupting)
    assert _sweep(sweep_world) == 3
    assert not (root / "data_archive/old").exists()
    assert len(_staged(root)) == 2  # kept beside the root for inspection


def test_sweep_never_replaces_a_file_that_appears_mid_run(sweep_world, monkeypatch):
    root = sweep_world["root"]
    target = root / "data_archive/old/a/new.csv"
    real = dc._copy_new

    def squatting(src, dst):
        real(src, dst)
        if str(src).endswith("new.csv"):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"someone else's bytes\n")

    monkeypatch.setattr(dc, "_copy_new", squatting)
    assert _sweep(sweep_world) == 3
    assert target.read_bytes() == b"someone else's bytes\n"
    assert (root / "data_archive/old/a/empty.flag").read_bytes() == b""
    assert [p.read_bytes() for p in _staged(root)] == [b"only here\n"]


def test_sweep_stops_on_a_data_file_whose_name_cannot_be_kept(sweep_world, capsys):
    (sweep_world["src"] / "a" / "prices（2026）.csv").write_bytes(b"odd name\n")
    assert _sweep(sweep_world) == 2
    out = capsys.readouterr().out
    assert "UNSAFE    a/prices（2026）.csv" in out
    assert "PASSED    a/secret_token.txt: a credential-shaped name, never read" in out
    assert not (sweep_world["root"] / "data_archive/old").exists()


def test_sweep_names_the_folders_it_passes_over(sweep_world, capsys):
    (sweep_world["src"] / "_locks").mkdir()
    (sweep_world["src"] / "_locks" / "held.csv").write_bytes(b"in a lock folder\n")
    assert _sweep(sweep_world) == 0
    out = capsys.readouterr().out
    assert "PASSED    .git: a .git folder, not data (1 files)" in out
    assert "PASSED    _locks: a _locks folder, not data (1 files)" in out


def test_sweep_passes_over_code_and_its_own_folders_in_any_case(sweep_world):
    # On the Windows desktop .GIT is .git, and MODEL.PY is code.
    src = sweep_world["src"]
    for rel, data in {
        ".GIT/objects/ab/cdef": b"git object\n",
        "__PYCACHE__/cache.bin": b"cache\n",
        "b/DATA_MANIFEST.JSON": b"{}\n",
        "b/MODEL.PY": b"print(1)\n",
        "b/prices.csv": b"only here too\n",
    }.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    assert _sweep(sweep_world) == 0
    out = sweep_world["root"] / "data_archive/old"
    got = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert "b/prices.csv" in got
    assert not [x for x in got if x.upper().startswith((".GIT", "__PYCACHE__"))]
    assert not [x for x in got if x.upper().endswith(("DATA_MANIFEST.JSON", ".PY"))]


def test_sweep_notes_a_passed_folder_it_cannot_fully_read(sweep_world, monkeypatch, capsys):
    (sweep_world["src"] / ".git" / "sub").mkdir()
    real = os.scandir

    def scandir(path="."):
        if os.path.basename(str(path)) == "sub":
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(dc.os, "scandir", scandir)
    assert _sweep(sweep_world) == 0
    assert "a .git folder, not data (1 files; some of it unreadable)" in capsys.readouterr().out


def test_a_folder_that_cannot_be_listed_stops_the_run(sweep_world, monkeypatch):
    real = os.scandir

    def scandir(path="."):
        if os.path.basename(str(path)) in ("data", "a"):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(dc.os, "scandir", scandir)
    root, out = sweep_world["root"], sweep_world["tmp"] / "i2.json"
    assert dc.main(["inventory", "--root", str(root), "--out", str(out)]) == 2
    assert dc.main(["sums", "--root", str(root)]) == 2
    assert _sweep(sweep_world) == 2


def test_a_read_only_source_does_not_make_a_read_only_copy(sweep_world):
    os.chmod(sweep_world["src"] / "a" / "new.csv", 0o444)
    assert _sweep(sweep_world) == 0
    assert os.stat(sweep_world["root"] / "data_archive/old/a/new.csv").st_mode & 0o200


@pytest.mark.parametrize("change", ["removed", "changed"])
def test_sweep_rechecks_a_stale_inventory(sweep_world, change):
    root = sweep_world["root"]
    twin = root / "data/x.csv"  # the inventory says the root holds a/same.csv's bytes here
    if change == "removed":
        twin.unlink()
    else:
        twin.write_bytes(b"x-bytes, refreshed\n")
    assert _sweep(sweep_world) == 0
    assert (root / "data_archive/old/a/same.csv").read_bytes() == b"x-bytes\n"


@pytest.mark.parametrize("where", ["folder", "file"])
def test_sweep_refuses_a_link_on_its_destination_path(sweep_world, tmp_path, where):
    root = sweep_world["root"]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if where == "folder":
        _symlink_or_skip(root / "data_archive/old", elsewhere, is_dir=True)
    else:  # a link to the very bytes sweep would copy: still not a file of the root
        (elsewhere / "new.csv").write_bytes(b"only here\n")
        _symlink_or_skip(root / "data_archive/old/a/new.csv", elsewhere / "new.csv")
    assert _sweep(sweep_world) == 3
    assert _staged(root) == []  # refused before anything was copied
    assert [p.name for p in elsewhere.iterdir()] == ([] if where == "folder" else ["new.csv"])


@pytest.mark.parametrize(
    "dest",
    [
        "data/x",
        "data_raw",
        "_logs/x",
        "a\\b",
        "../out",
        "",
        "./data/old",
        ".",
        "a/./b",
        "DATA/old",
        "_LOGS/x",
        "tokens/x",
        "a/CON",
    ],
)
def test_sweep_refuses_the_live_trees_and_odd_destinations(sweep_world, dest):
    assert _sweep(sweep_world, dest=dest) == 2


def test_sweep_takes_a_key_value_destination(sweep_world):
    assert _sweep(sweep_world, dest="data_archive/old/ticker=AAPL") == 0
    out = sweep_world["root"] / "data_archive/old/ticker=AAPL"
    assert (out / "a/new.csv").read_bytes() == b"only here\n"


@pytest.mark.parametrize(
    "dest",
    [
        "data_archive/=x",
        "data_archive/a=b=c",
        "data_archive/x=",
        "data_archive/ticker=AA PL",
        "data_archive/ticker=A$B",
        "data_archive/ticker=A.",
    ],
)
def test_sweep_refuses_a_malformed_key_value_destination(sweep_world, dest):
    assert _sweep(sweep_world, dest=dest) == 2
    assert not (sweep_world["root"] / dest).exists()


def test_sweep_refuses_a_source_inside_the_root(sweep_world):
    assert _sweep(sweep_world, source=sweep_world["root"] / "data") == 2


# ---------------------------------------------------------------- sums, filters, names


def test_sums_lists_the_root_but_not_logs_credentials_or_itself(world):
    root = world["root"]
    n, _total, digest = dc.write_sums(root)
    body = (root / dc.SUMS).read_bytes()
    assert hashlib.sha256(body).hexdigest() == digest
    lines = body.decode("utf-8").splitlines()
    paths = [line[66:] for line in lines]
    assert paths == sorted(paths) and n == len(lines)
    assert "data/x.csv" in paths
    assert not any(p.startswith("_logs/") or "credential" in p or p == dc.SUMS for p in paths)
    assert all(line[64:66] == "  " for line in lines)
    dc.write_sums(root)  # regenerating replaces the list and does not list it
    assert dc.SUMS not in (root / dc.SUMS).read_text(encoding="utf-8")
    rclone = shutil.which("rclone")
    if rclone:
        cp = subprocess.run(
            [
                rclone,
                "checksum",
                "sha256",
                str(root / dc.SUMS),
                str(root),
                "--exclude",
                "/SHA256SUMS",
            ]
            + ["--exclude", "/_logs/**", "--exclude", "*credential*"],
            capture_output=True,
            text=True,
        )
        assert cp.returncode == 0, cp.stderr


def test_sums_never_lists_its_own_list_in_another_case(world):
    # On Windows sha256sums is the same file as SHA256SUMS: never a line of its own list.
    root = world["root"]
    (root / "sha256sums").write_text("0" * 64 + "  data/x.csv\n", encoding="utf-8")
    (root / ".sha256sums.1234.TMP").write_text("partial\n", encoding="utf-8")
    dc.write_sums(root)
    paths = [line[66:] for line in (root / dc.SUMS).read_text(encoding="utf-8").splitlines()]
    assert "sha256sums" not in paths and ".sha256sums.1234.TMP" not in paths
    assert "data/x.csv" in paths


def test_sums_never_writes_through_a_link(world, tmp_path):
    root = world["root"]
    victim = tmp_path / "victim.csv"
    victim.write_bytes(b"precious bytes\n")
    _symlink_or_skip(root / "SHA256SUMS.tmp", victim)  # the old fixed temp name
    assert dc.main(["sums", "--root", str(root)]) == 0
    assert victim.read_bytes() == b"precious bytes\n"
    assert not os.path.islink(root / dc.SUMS)
    (root / dc.SUMS).unlink()
    _symlink_or_skip(root / dc.SUMS, victim)  # a link where the list goes: refused
    assert dc.main(["sums", "--root", str(root)]) == 2
    assert victim.read_bytes() == b"precious bytes\n"


def test_outputs_never_write_through_a_link(world, tmp_path):
    victim = tmp_path / "victim.json"
    victim.write_bytes(b"precious bytes\n")
    linked = world["tmp"] / "linked.json"
    _symlink_or_skip(linked, victim)
    args = ["inventory", "--root", str(world["root"]), "--out"]
    assert dc.main([*args, str(linked)]) == 2
    _symlink_or_skip(world["tmp"] / "plain.json.tmp", victim)  # the old fixed temp name
    assert dc.main([*args, str(world["tmp"] / "plain.json")]) == 0
    assert victim.read_bytes() == b"precious bytes\n"
    assert not [p for p in world["tmp"].iterdir() if p.name.startswith(".plain.json.")]


def test_outputs_never_go_through_a_linked_logs_folder(world):
    root = world["root"]
    before = _root_hashes(root)
    shutil.rmtree(root / "_logs")
    _symlink_or_skip(root / "_logs", root / "data", is_dir=True)  # a link into a live tree
    out = root / "_logs" / "x.csv"
    assert dc.main(["inventory", "--root", str(root), "--out", str(out)]) == 2
    after = _root_hashes(root)
    assert {k: v for k, v in after.items() if k.startswith("data/")} == {
        k: v for k, v in before.items() if k.startswith("data/")
    }


def test_copy_never_writes_its_log_to_a_hard_linked_file(world, tmp_path):
    _plan(world)
    _bytecheck(world)
    victim = tmp_path / "victim.csv"
    victim.write_bytes(b"precious bytes\n")
    try:
        os.link(victim, world["tmp"] / "log.jsonl")
    except OSError as e:
        pytest.skip(f"hard links are not available here: {e}")
    assert _copy(world, "--log", str(world["tmp"] / "log.jsonl")) == 0
    assert victim.read_bytes() == b"precious bytes\n"
    assert len(list(world["tmp"].glob("log-*.jsonl"))) == 1  # the log, a new file beside


def test_copy_never_writes_its_log_through_a_link(world, tmp_path):
    _plan(world)
    _bytecheck(world)
    victim = tmp_path / "victim.csv"
    victim.write_bytes(b"precious bytes\n")
    _symlink_or_skip(world["tmp"] / "log.jsonl", victim)
    dangling = world["tmp"] / "dangling.jsonl"  # a link to a file not there yet
    _symlink_or_skip(dangling, tmp_path / "not-yet.jsonl")
    assert _copy(world, "--log", str(world["tmp"] / "log.jsonl")) == 0
    assert _copy(world, "--log", str(dangling)) == 0  # nothing left to fetch: no log at all
    assert victim.read_bytes() == b"precious bytes\n" and not (tmp_path / "not-yet.jsonl").exists()
    assert os.path.islink(world["tmp"] / "log.jsonl") and os.path.islink(dangling)


@pytest.mark.parametrize("there", ["a file", "a dangling link", "a folder"])
def test_the_copy_log_never_opens_a_path_that_exists(world, tmp_path, monkeypatch, there):
    # The log's name carries the run's time and a random part; were it ever taken already,
    # the run stops before any download. Windows's CREATE_NEW follows a dangling link at
    # the last part of the path, so a link is refused before any open.
    _plan(world)
    _bytecheck(world)
    taken = world["tmp"] / "taken.jsonl"
    elsewhere = tmp_path / "not-yet.jsonl"
    if there == "a file":
        taken.write_bytes(b"their bytes\n")
    elif there == "a folder":
        taken.mkdir()
    else:
        _symlink_or_skip(taken, elsewhere)
    monkeypatch.setattr(dc, "_log_name", lambda base: taken)
    real_open = os.open

    def create_new_as_on_windows(path, flags, *a, **k):
        if flags & os.O_EXCL and os.path.islink(path) and not os.path.exists(path):
            path = os.path.realpath(path)  # the I/O manager reparses to the target
        return real_open(path, flags, *a, **k)

    monkeypatch.setattr(dc.os, "open", create_new_as_on_windows)
    before = _fetched(world)  # bytecheck's downloads
    assert _copy(world) == 2
    assert _fetched(world) == before and not elsewhere.exists()
    assert there != "a file" or taken.read_bytes() == b"their bytes\n"


LOG_TARGETS = [
    "the plan's ledger",
    "the inventory",
    "someone else's notes",
    "someone else's JSON lines",
    "an empty file",
    "a file in a secrets folder",
    "rclone.conf",
    "a folder",
]


@pytest.mark.parametrize("log", LOG_TARGETS)
def test_the_copy_log_is_always_a_new_file(tmp_path, monkeypatch, log):
    # Nothing that was there is read, followed or appended to: not card 3's ledger, not an
    # empty file of someone else's, not a file in a credential-shaped folder.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    data = d.folder("data", "areaA")
    d.file("prices.csv", data, b"drive only\n")
    late = d.file("late.csv", data, b"fails the first time\n")
    w = _one_area(tmp_path, monkeypatch, d)
    _plan(w)
    t = w["tmp"]
    target = {"the plan's ledger": t / "p_ledger.csv", "the inventory": t / "i.json"}.get(log)
    if target is None:
        name = {
            "someone else's JSON lines": "events.jsonl",
            "an empty file": "done.flag",
            "a file in a secrets folder": "secrets/copy.jsonl",
            "rclone.conf": "rclone.conf",
            "a folder": "a-folder",
        }.get(log, "notes.txt")
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if log == "a folder":
            target.mkdir()
        else:
            body = {"an empty file": b"", "someone else's JSON lines": b'{"event": "x"}\n'}
            target.write_bytes(body.get(log, b"[gdrive]\ntoken = x\n"))
    before = None if target.is_dir() else target.read_bytes()
    opened = []
    real_open = open

    def spy(file, *a, **k):
        opened.append(os.path.basename(str(file)))
        return real_open(file, *a, **k)

    monkeypatch.setattr(dc, "open", spy, raising=False)
    monkeypatch.setenv("FAKE_FAIL_IDS", late)
    assert _copy(w, "--log", str(target)) == 4  # a new log beside it
    monkeypatch.delenv("FAKE_FAIL_IDS")
    assert _copy(w, "--log", str(target)) == 0  # the same command again starts another
    assert target.name not in opened
    if target.is_dir():  # a folder takes the logs, and nothing else changes in it
        logs = list(target.glob("p_copy-*.jsonl"))
        assert sorted(target.iterdir()) == sorted(logs)
    else:
        assert target.read_bytes() == before
        logs = list(target.parent.glob(f"{target.stem}-*.jsonl"))
    logs.sort(key=lambda p: p.stat().st_mtime_ns)
    first, second = (p.read_text(encoding="utf-8").splitlines() for p in logs)
    # a failed download is logged as it fails, before anything is published
    assert [json.loads(x)["status"][:2] for x in first] == ["do", "ok"]
    assert [json.loads(x)["status"][:2] for x in second] == ["ok"]


def test_the_copy_log_never_lands_in_the_live_trees(tmp_path, monkeypatch):
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    data = d.folder("data", "areaA")
    d.file("prices.csv", data, b"drive only\n")
    late = d.file("late.csv", data, b"fails the first time\n")
    w = _one_area(tmp_path, monkeypatch, d, {"data/keep.csv": b"keep\n"})
    _plan(w)
    assert _copy(w, "--log", str(w["root"] / "data" / "copy.jsonl")) == 2
    assert list((w["root"] / "data").glob("copy*")) == [] and _fetched(w) == []
    (w["root"] / "_logs").mkdir(exist_ok=True)
    command = ["--log", str(w["root"] / "_logs" / "copy.jsonl")]  # its own place
    monkeypatch.setenv("FAKE_FAIL_IDS", late)
    assert _copy(w, *command) == 4
    monkeypatch.delenv("FAKE_FAIL_IDS")
    assert _copy(w, *command) == 0  # the same command again: a rerun resumes
    logs = list((w["root"] / "_logs").glob("copy-*.jsonl"))
    assert sorted(len(p.read_text(encoding="utf-8").splitlines()) for p in logs) == [1, 2]


@pytest.mark.parametrize("spelled", ["the folder", "the folder and a separator"])
def test_a_log_named_by_its_folder_goes_in_that_folder(tmp_path, monkeypatch, spelled):
    # A card may name the root's _logs folder; the log goes in it, not beside it at the
    # root's top. A folder that is not there stops the run before the census.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    d.file("prices.csv", d.folder("data", "areaA"), b"drive only\n")
    w = _one_area(tmp_path, monkeypatch, d)
    _plan(w)
    logs = w["root"] / "_logs"
    logs.mkdir(exist_ok=True)
    sep = os.sep if spelled.endswith("separator") else ""
    assert _copy(w, "--log", str(tmp_path / "no-such-folder") + os.sep) == 2
    assert _fetched(w) == []
    assert _copy(w, "--log", str(logs) + sep) == 0
    assert len(list(logs.glob("p_copy-*.jsonl"))) == len(list(logs.iterdir())) == 1
    assert list(w["root"].glob("_logs-*")) == []


def test_one_download_the_tool_cannot_read_fails_alone(tmp_path, monkeypatch):
    # Say an antivirus holds one fresh download: that object fails, the others come home,
    # and a rerun fetches only it.
    d = FakeDrive()
    d.folder("A", "root", "areaA")
    data = d.folder("data", "areaA")
    held = d.file("flagged.bin", data, b"a false positive\n")
    good = d.file("prices.csv", data, b"drive only\n")
    w = _one_area(tmp_path, monkeypatch, d)
    rows = _by_id(_plan(w))
    real = dc.hash_file

    def antivirus(path):
        if os.path.basename(str(path)) == held:
            raise PermissionError(errno.EACCES, "the file contains a virus", str(path))
        return real(path)

    monkeypatch.setattr(dc, "hash_file", antivirus)
    assert _copy(w) == 4
    assert (w["root"] / rows[good]["dest"]).read_bytes() == b"drive only\n"
    assert not (w["root"] / rows[held]["dest"]).exists()
    assert dc._staging(w["root"]).exists() is False or not any(
        p.is_file() for p in dc._staging(w["root"]).rglob("*")
    )
    assert any("download unreadable" in line for line in _copy_log_lines(w))
    monkeypatch.setattr(dc, "hash_file", real)
    first = len(_fetched(w))
    assert _copy(w) == 0 and _verify(w) == 0
    assert _fetched(w)[first:] == [held]


def test_the_rclone_filter_agrees_with_the_tool(tmp_path):
    rclone = shutil.which("rclone")
    if not rclone:
        pytest.skip("rclone is not installed here")
    samples = [
        "data/x.csv",
        "data/credit_risk.csv",
        "data/keys.csv",
        "data/pass.csv",
        "data_processed/ibkr/flex_credentials.json",
        "data_processed/ibkr/FLEX_CREDENTIALS.JSON",
        "cfg/.env",
        "cfg/.env.local",
        "cfg/server.pem",
        "cfg/rclone.conf",
        "cfg/config",
        "cfg/CONFIG",
        "mirror.git/config",
        "repo/.git/worktrees/w/config.worktree",
        "config/settings.csv",
        "data/config.csv",
        "repo/.git/config",
        "repo/.git/HEAD",
        "keys/id_rsa",
        "keys/id_ed25519.pub",
        "secrets/inner/file.csv",
        "a/api_token.txt",
        "_logs/run.log",
        "deep/_logs/kept.log",
        "SHA256SUMS",
    ]
    root = tmp_path / "r"
    for s in samples:
        p = root / s
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    flt = tmp_path / "exclude.txt"
    flt.write_text(dc.filters_text(), encoding="utf-8")
    cp = subprocess.run(
        [
            rclone,
            "lsf",
            "-R",
            "--files-only",
            "--exclude-from",
            str(flt),
            "--ignore-case",
            str(root),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    kept_by_rclone = set(cp.stdout.split())
    kept_by_tool = {
        s for s in samples if not s.startswith("_logs/") and not dc.credential_shaped(s)
    }
    assert kept_by_rclone == kept_by_tool


def test_windows_safe_names():
    assert dc.win_safe("ticker=AAPL") and dc.win_safe("a.csv.gz") and dc.win_safe("é.csv")
    for bad in (
        "a:b",
        "CON",
        "con.txt",
        "LPT1.log",
        "trailing.",
        "trailing ",
        "",
        "..",
        "a|b",
        "tab\t",
        "del\x7f",
        "q‛z.csv",  # rclone's escape character
        "c␁d.csv",  # a control picture
        "a：b.csv",  # a full-width colon
        "x" * 256,  # over NTFS's 255 per name
        "COM¹",
        "lpt³.txt",
        "CONIN$",
        "conout$.log",
    ):
        assert not dc.win_safe(bad), bad


def test_names_that_clash_on_windows_clash_here():
    taken = dc.Taken(["a/file.csv"], [])
    assert not taken.free("a/fıle.csv")  # NTFS upcases "ı" and "i" alike
    assert not taken.free("A/FILE.CSV") and taken.free("a/file2.csv")


def test_credential_shaped_matches_any_component():
    assert dc.credential_shaped("x/Secrets/y.csv")
    assert dc.credential_shaped("ibkr/flex_credentials.json")
    assert dc.credential_shaped("cfg/rclone.conf") and dc.credential_shaped("repo/.git/config")
    assert not dc.credential_shaped("data/bloomberg/sp500_credit_risk.csv")
    assert not dc.credential_shaped("data/keys.csv")
    assert dc.credential_shaped("cfg/config") and dc.credential_shaped("mirror.git/CONFIG")
    assert dc.credential_shaped("repo/.git/worktrees/w/config.worktree")
    assert not dc.credential_shaped("config/settings.csv")  # a folder named config: data
    assert not dc.credential_shaped("data/config.csv")
    assert dc.credential_shaped("deploy/prod.env") and dc.credential_shaped("x/.env.local")


def test_the_default_areas_match_the_inventory_record_and_their_modes():
    text = (_REPO / "docs" / "DATA_INVENTORY.md").read_text(encoding="utf-8")
    section = text.split("### §C.3", 1)[1].split("\n---", 1)[0]
    rows = [
        r for r in section.splitlines() if r.startswith("| ") and r.split("|")[1].strip().isdigit()
    ]
    assert len(rows) == 4
    for a in dc.DEFAULT_AREAS:
        # One row of the §C.3 record holds each area: its id and its folder's name, and,
        # in the row's "Folder (id)" cell, the folder that holds it, so an agent can find
        # the area again from the record alone. A child or sibling id elsewhere in the
        # row is not its parent.
        mine = [r for r in rows if a["id"] in r]
        assert len(mine) == 1, a["name"]
        cells = [c.strip() for c in mine[0].split("|")]
        assert len(cells) == 6, a["name"]  # "", area, folder (id), holds, treatment, ""
        assert f"`{a['folder']}`" in mine[0] or f"`{a['folder']}/`" in mine[0], a["name"]
        where = "top of My Drive" if a["parent"] == "root" else a["parent"]
        assert a["parent"] != a["id"] and where in cells[2], f"{a['name']}: parent {a['parent']}"
    modes = {a["name"]: a["mode"] for a in dc.DEFAULT_AREAS}
    assert modes == {
        "swe-local-only": "consolidate",
        "SmartWheelData": "consolidate",
        "smart-wheel-engine-git": "consolidate",
        "day-bot-local-archive/vendor_swe_data": "read-only",
        "day-bot-local-archive/vendor_swe_data_raw": "read-only",
        "day-bot-local-archive/vendor_swe_data_processed": "read-only",
        "day-bot-local-archive/data_raw": "read-only",
    }
    dc._check_areas([dict(a) for a in dc.DEFAULT_AREAS])
