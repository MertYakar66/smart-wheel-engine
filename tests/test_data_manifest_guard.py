"""scripts/data_manifest.py — the private-files guard, on temporary roots only.

D40 point 19 holds every ``build`` back until the walker skips account folders and
credential-named files, "with a test that proves it". These are the tests.

- **The list.** ``build`` and ``check --extra`` look only into the folders ``LISTED``
  names; today's rows are all in them.
- **The names.** ``private_reason`` knows account and credential names in any spelling a
  person or a program would use, copies and packed files among them, and leaves ordinary
  data names alone.
- **Links.** A symbolic link or a junction is never followed.
- **What is said.** Counts by reason, never a name.
- **What is refused.** A manifest that names a private path, to write or to use, and a root
  inside a private folder.

Every root is made under a temporary folder and passed with ``--root``, and every manifest
is written with ``--out``: no test reads ``SWE_DATA_ROOT`` or writes the committed manifest.
The account ids are made at run time from two halves, so no account-shaped text sits in the
repository.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "data_manifest_for_guard", _REPO / "scripts" / "data_manifest.py"
)
dm = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(dm)


_ID = "U" + "1234567"  # account-shaped, synthetic, assembled here
_PAPER_ID = "DU" + "7654321"
_FA_ID = "F" + "1234567"  # an advisor (FA) account id
_DEMO_FA_ID = "DF" + "7654321"

# The ordinary data files of a synthetic root, and the private ones the guard leaves out.
_PUBLIC = {
    "data/bloomberg/sp500_ohlcv.csv": b"date,ticker,close\n2026-01-02,AAPL,1\n",
    "data/bloomberg/deep/slice.csv.gz": b"\x1f\x8b" + b"x" * 50,
    "data_raw/bloomberg/ticks/SPY_ticks.csv.gz": b"\x1f\x8b" + b"y" * 20,
    "data_raw/yfinance/credit_spreads.csv": b"date,spread\n2026-01-02,1.0\n",
    "data_processed/trade_universe/universe.csv": b"ticker\nAAPL\n",
}
_PRIVATE = {
    # in listed folders: the names keep them out
    "data/bloomberg/ibkr/positions.csv": b"synthetic\n",  # a folder, never entered
    "data_raw/yfinance/accounts/summary.csv": b"synthetic\n",  # a folder, never entered
    f"data_raw/ohlcv/{_ID}_2026.csv": b"synthetic\n",
    "data/bloomberg/AccountStatement.csv": b"synthetic\n",
    "data/features/secrets/notes.csv": b"synthetic\n",  # a folder, never entered
    "data/bloomberg/flex_credentials.json": b"{}\n",
    "data/bloomberg/.env": b"SYNTHETIC=1\n",
    "data_archive/data-drive-migration/rclone.conf": b"[synthetic]\n",
    # in folders that are not listed: never looked at
    "data_processed/ibkr/positions.csv": b"synthetic\n",
    "data_processed/ibkr/2026/statement.xml": b"<synthetic/>\n",
    "data_archive/drive-legacy/plain_name.csv": b"synthetic\n",
    "data/plain_name.csv": b"synthetic\n",
}
# One count per folder not entered or file refused.
_EXPECTED_LEFT_OUT = (
    "guard: left out 11 path(s) (account 4, credential 4, not listed 3; names not shown)"
)
# Words that would betray a private path in any output.
_TELLTALES = (
    "positions",
    "statement",
    "Statement",
    "summary",
    "notes.csv",
    "flex_cred",
    "rclone",
    ".env",
    "plain_name",
    _ID,
)


def _write(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def _root(tmp_path: Path, private: bool = True) -> Path:
    root = tmp_path / "root"
    _write(root, _PUBLIC)
    if private:
        _write(root, _PRIVATE)
    return root


def _build(root: Path, out: Path) -> int:
    return dm.main(["build", "--root", str(root), "--out", str(out)])


def _paths(out: Path) -> set[str]:
    return {f["path"] for f in json.loads(out.read_text(encoding="utf-8"))["files"]}


# --------------------------------------------------------------------------
# private_reason: which names are private
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    [
        "data_processed/ibkr/positions.csv",
        "DATA_PROCESSED/IBKR/positions.csv",
        "data_processed\\Ibkr\\positions.csv",
        "data_processed/iBkR_flex/q.xml",
        "data_raw/IBKR-2026-11/s.xml",
        "data_archive/old/ibkr_exports/a.csv",
        "data_raw/flex_queries/q.xml",
        "data_raw/Flex/q.xml",
        "data/accounts/summary.csv",
        "data/Account Summary.csv",
        "data_raw/pm-private/rows.csv",
        "data_raw/PM_Private/rows.csv",
        "data_raw/brokerage/x.csv",
        f"data_raw/statements/{_ID}_2026.csv",
        f"data_raw/{_PAPER_ID.lower()}.xml",
        "data/ｉｂｋｒ/x.csv",  # full-width letters
        "data_raw/interactive_brokers/x.csv",
        "data_raw/IB/x.csv",
        "data_raw/tws/x.csv",
        "data_raw/broker/x.csv",
        "data/positions.csv",
        "data/portfolio_snapshot.json",
        "data/wheel_ledger.json",
        "data/nav_history.csv",
        "data/balances.csv",
        f"data_raw/Statement20260101{_ID}.csv",  # an account id fused into a word
        "data/positions2026.csv",
        "data/positions20261124.csv",
        "data/pnl2026q4.csv",
        "data/holdings2026.csv",
        "data/portfolio2026.xlsx",
        "data/ledger2025.csv",
        "data/nav20261124.csv",
        "data/20261124positions.csv",
        # copies of the private folder, as Windows and backups name them
        "data_raw/pm-private (1)/notes.md",
        "data_raw/pm-private.bak/notes.md",
        "data_raw/pm-private-backup/notes.md",
        "data_raw/pmprivate/notes.md",
        "data_raw/Copy of pm-private/notes.md",
        "data_raw/old_pm-private_2026/notes.md",
        # advisor (FA) and demo-FA account ids, and the whole-word range of 6 to 9 digits
        f"data/{_FA_ID}.csv",
        f"data/{_DEMO_FA_ID.lower()}.xml",
        f"data_raw/Statement20260101{_FA_ID}.csv",
        "data/" + "F" + "123456" + ".csv",
        "data/" + "DF" + "123456789" + ".csv",
        "data/" + "U" + "123456789" + "_2026.csv",
        # other spellings that cannot be market data
        "data/P&L.csv",
        "data/p_l_2026.csv",
        "data/profit_and_loss.csv",
        "data/ProfitAndLoss.csv",
        "data/ActivityStatement.csv",
        "data/activity_statement_2026.csv",
        "data/PortfolioAnalyst_2026.pdf",
        "data/net_liquidation.csv",
        "data/trade_confirmations.csv",
        "data/InteractiveBrokers/x.csv",
        "data/AccountSummary.html",
        "data/dividends_received.csv",
        "data/DividendsReceived2026.csv",
        "data/tax_lots.csv",
        "data/TaxLot_2026.csv",
        "data/realized_gains.csv",
        "data/unrealized_gains_2026.csv",
        "data/cost_basis.csv",
        "data/wash_sales.csv",
        "data/1099-B.pdf",
        "data/1099b_2025.pdf",
        "data/1099-DIV_2025.pdf",
        "data/W-8BEN_2026.pdf",
        "data/1099_2025.pdf",
        "data/2025_1099.pdf",
        "data/1099-2024-composite.pdf",
        "data/Form1099_2025.pdf",
        "data/Form1099-B_2025.pdf",
        "data/1099s_2025.pdf",
        "data/1099_tax_2025.pdf",
        "data/DailyPnL.csv",  # "pnl" inside a word, which no English word holds
        # words that only their capitals keep apart, or nothing does
        "data/AccountStatement.pdf",
        "data/accountstatement.pdf",
        "data/BrokerageStatement.pdf",
        "data/OpenPositions.xml",
        "data/TradeConfirms.xml",
        "data/trade_confirms.xml",
        "data/MyFlexQuery.xml",
        "data/myflexquery.xml",
        "data/MyIBKRData.csv",
        "data/myibkrdata.csv",
        "data/ChangeInNAV.csv",
        "data_raw/\u0130BKR/x.csv",  # a capital I with a dot
        "data/AccountStatement.pdf.zip",
        # an account id after a word, and with a separator inside
        f"data/Statement{_ID}.csv",
        f"data/statement{_ID.lower()}.csv",
        "data/U-" + "1234567.csv",
        "data/U_" + "1234567.csv",
        "data/DU " + "7654321.csv",
        "data/realizedpnl.csv",
    ],
)
def test_account_paths_are_private(rel):
    assert dm.private_reason(rel) == "account"


@pytest.mark.parametrize(
    "rel",
    [
        "data/flex_credentials.json",
        "data/FLEX-Credentials.JSON",
        "data/.env",
        "data/.env.local",
        "data/rclone.conf",
        "data/RClone.Conf",
        "data/server.pem",
        "data/client.p12",
        "data/id_ed25519",
        "data/my-api-key.txt",
        "data/API_KEY.txt",
        "data/api key.txt",
        "data/client_secret_1.json",
        "data/token.txt",
        "data/oauth.json",
        "data/vault.kdbx",
        "data/private_rows.csv.gpg",
        "data/secrets/x.csv",
        "data/passwords.txt",
        "data\\Credentials\\x.csv",
        "data/prod.env",
        "data/rclone.conf.bak",
        "data/rclone (1).conf",
        "data/id_rsa.bak",
        "data/key.json",
        "data/.env - Copy",
        "data/.env - Copy (2)",
        "data/.netrc - Copy",
        "data/keys (1).txt",
        "data/key - Copy.json",
        "data/key_backup.json",
        "data/key-backup.json",
        "data/Copy of .pgpass",
        # other spellings that cannot be market data
        "data/db_pass.txt",
        "data/dbpass.txt",
        "data/pwd.txt",
        "data/cookies.sqlite",
        "data/Cookies",
        "data/bearer.txt",
        "data/jwt.txt",
        "data/kubeconfig",
        "data/.boto",
        "data/auth2026.json",  # a short credential word fused with digits
        # a key by the last word of its name, a packed file, a tool's own folder
        "data/theta_key.txt",
        "data/gcp-key.json",
        "data/ThetaKey.txt",
        "data/passphrase.txt",
        "data/server.pem.gz",
        "data/prod.env.zip",
        "data/rclone.conf.7z",
        "data/.ssh/config",
        "data/.aws/config",
        "data/KEY.json",
        "data/env.backup",
        "data/env.bak",
        "data/env (1)",
    ],
)
def test_credential_paths_are_private(rel):
    assert dm.private_reason(rel) == "credential"


@pytest.mark.parametrize(
    "rel",
    [
        "data/bloomberg/sp500_ohlcv.csv",
        "data/bloomberg/sp500_vol_iv_full.csv",
        "data_raw/bloomberg/ticks/SPY_ticks.csv.gz",
        "data_processed/trade_universe/universe.csv",
        "data/features/options_features/ticker=AAPL/part.parquet",
        "data_raw/yfinance/credit_spreads.csv",
        "data/accounting_ratios.csv",
        "data/key_dates.csv",
        # KeyCorp and Keysight in the per-ticker stores
        "data_processed/option_premium/KEY.parquet",
        "data_processed/option_premium/KEYS.parquet",
        "data/bloomberg/per_name/KEY.csv",
        "data/bloomberg/per_name/KEYS.csv.gz",
        "data/features/regime/ticker=KEY/part.parquet",
        "data/features/regime/ticker=KEYS/part.parquet",
        # a ticker, or a word that ends like an id's first letter, beside a date
        "data_raw/ohlcv/F_20260102.csv",
        "data_raw/ohlcv/U-20260102.csv",
        "data_raw/ohlcv/etf20260102.csv",
        "data_raw/vendor/etf_1234567.csv",
        "data_raw/U_ticks.csv",
        "data_archive/backup-drive-tier-c-2026-07-22/data/x.csv",
        # words ordinary market and fundamentals data also uses stay public
        "data_raw/vendor/trades_2026-11.csv",
        "data_raw/vendor/orders_book.csv",
        "data/fundamentals/balance_sheet.csv",
        "data/fundamentals/income_statement.csv",
        "data/nlp/tokenizer.json",
        "data/nlp/tokenisation_rules.json",
        "data/keyboard_layout.json",
        "data/monkey.csv",
        "data/positional_encoding.npy",
        "data/navigation.md",
        "data/fundamentals/income_statement_2025.csv",
        "data/fundamentals/gross_margin.csv",
        "data_raw/vendor/VXF2026.csv",  # a futures month code, not an account id
        "data_raw/vendor/ESU26_ticks.csv",
        # words public data also uses; whether to refuse them is the Operator's question
        "data_raw/sec/insider_transactions.csv",
        "data_raw/fed/bank_holding_companies.csv",
        "data_raw/vendor/trading_session_stats.csv",
        "data/fundamentals/dividends.csv",
        "data/fundamentals/dividend_history.csv",
        "data/fundamentals/cost_of_capital.csv",
        "data/environment_indicators.csv",
        "data/env_regime_labels.csv",
        "data/fund_realized_volatility.csv",
        "data/sp_nlp_sentiment.csv",
        # a bare 1099, or one beside a word that is not a year or a form kind, stays public
        "data/strikes_1099_bid.csv",
        "data_raw/vendor/SPX_1099_C.csv",
        "data/sp500_1099.csv",
        "data/bars_1099.csv",
        "data/form_1099.csv",
    ],
)
def test_ordinary_data_paths_are_not_private(rel):
    assert dm.private_reason(rel) is None


# --------------------------------------------------------------------------
# build: what it leaves out, what it says, and what it refuses
# --------------------------------------------------------------------------


def test_build_leaves_private_paths_out_and_counts_them(tmp_path, capsys):
    root = _root(tmp_path)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    text = capsys.readouterr().out
    assert _paths(out) == set(_PUBLIC)
    assert _EXPECTED_LEFT_OUT in text
    for word in _TELLTALES:
        assert word not in text
    rows = json.loads(out.read_text(encoding="utf-8"))["files"]
    assert not [r for r in rows if dm.private_reason(r["path"])]


def test_build_says_when_it_left_nothing_out(tmp_path, capsys):
    root = _root(tmp_path, private=False)
    assert _build(root, tmp_path / "m.json") == 0
    assert "guard: left out 0 path(s)\n" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["ibkr", "IBKR", "Ibkr", "iBkR", "IBKR_flex", "ibkr-2026"])
def test_the_account_fence_is_left_out_in_any_case(tmp_path, name, capsys):
    root = _root(tmp_path, private=False)
    _write(root, {f"data/bloomberg/{name}/positions.csv": b"synthetic\n"})
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    assert _paths(out) == set(_PUBLIC)
    assert "account 1" in capsys.readouterr().out


def test_only_listed_folders_are_looked_into(tmp_path, monkeypatch, capsys):
    """An ordinary name outside the list stays out; on the list, the same file is a row."""
    root = _root(tmp_path, private=False)
    _write(root, {"data_raw/new_store/2026/quotes.csv": b"date\n2026-01-05\n"})
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    assert _paths(out) == set(_PUBLIC)
    assert "(not listed 1; names not shown)" in capsys.readouterr().out
    monkeypatch.setattr(dm, "LISTED", (*dm.LISTED, "data_raw/new_store"))
    assert _build(root, out) == 0
    assert _paths(out) == set(_PUBLIC) | {"data_raw/new_store/2026/quotes.csv"}


def test_a_rebuild_keeps_the_rows_the_manifest_already_has(tmp_path):
    """A row outside the list is not dropped in silence when the manifest is built again."""
    root = _root(tmp_path, private=False)
    kept = "data_archive/older_store/x.csv"
    _write(root, {kept: b"x\n", "data_archive/older_store/new.csv": b"y\n"})
    out = tmp_path / "m.json"
    row = {"path": kept, "size": 2, "sha256": "0" * 64, "group": "archive"}
    out.write_text(json.dumps({"schema": dm.SCHEMA, "files": [row]}), encoding="utf-8")
    assert _build(root, out) == 0
    assert _paths(out) == set(_PUBLIC) | {kept}


def test_the_names_hold_even_when_the_list_names_the_fence(tmp_path, monkeypatch, capsys):
    root = _root(tmp_path)
    monkeypatch.setattr(dm, "LISTED", ("data_processed", "data_processed/ibkr"))
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    assert _paths(out) == {"data_processed/trade_universe/universe.csv"}
    assert "positions" not in capsys.readouterr().out


def test_build_refuses_to_write_a_manifest_that_would_carry_a_private_path(
    tmp_path, monkeypatch, capsys
):
    """If the walker ever let a private path through, build writes nothing."""
    root = _root(tmp_path)
    out = tmp_path / "m.json"
    out.write_text("the manifest before\n", encoding="utf-8")
    leak = "data_processed/ibkr/positions.csv"

    def leaky_walk(root_, left_out=None, rows=()):
        yield leak, root_ / leak

    monkeypatch.setattr(dm, "iter_root_files", leaky_walk)
    assert _build(root, out) == 2
    captured = capsys.readouterr()
    assert "build refused: 1 row(s) would carry a private path" in captured.err
    assert "positions" not in captured.out + captured.err
    assert out.read_text(encoding="utf-8") == "the manifest before\n"


def _link_or_skip(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:  # Windows without the symlink right
        pytest.skip(f"symbolic links cannot be made here: {exc}")


def test_build_never_follows_a_symbolic_link(tmp_path, capsys):
    root = _root(tmp_path)
    fence = root / "data_processed" / "ibkr"
    _link_or_skip(fence / "positions.csv", root / "data" / "bloomberg" / "linked.csv")
    _link_or_skip(fence, root / "data" / "bloomberg" / "mirror")
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    assert _paths(out) == set(_PUBLIC)
    text = capsys.readouterr().out
    assert "link 2" in text and "positions" not in text


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
def test_build_never_follows_a_junction(tmp_path, capsys):
    winapi = pytest.importorskip("_winapi")
    root = _root(tmp_path)
    junction = root / "data" / "bloomberg" / "junction"
    winapi.CreateJunction(str(root / "data_processed" / "ibkr"), str(junction))
    try:
        out = tmp_path / "m.json"
        assert _build(root, out) == 0
        assert _paths(out) == set(_PUBLIC)
        text = capsys.readouterr().out
        assert "link 1" in text and "positions" not in text
    finally:
        os.rmdir(junction)  # removes the junction only, never its target


def test_check_extra_never_names_a_private_file(tmp_path, capsys):
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    _write(root, _PRIVATE)
    _write(root, {"data/bloomberg/new_panel.csv": b"date\n2026-01-05\n"})
    capsys.readouterr()
    assert dm.main(["check", "--root", str(root), "--manifest", str(out), "--extra"]) == 0
    text = capsys.readouterr().out
    assert "EXTRA      data/bloomberg/new_panel.csv" in text
    assert "extra data files in the listed folders, not in the manifest: 1" in text
    assert _EXPECTED_LEFT_OUT in text
    for word in _TELLTALES:
        assert word not in text


_FENCED = "data_processed/ibkr/positions.csv"


def _carry_private(manifest: dict, where: str) -> None:
    if where == "path":
        row = {"path": _FENCED, "size": 10, "sha256": "0" * 64, "group": "x"}
        manifest["files"].append(row)
    elif where == "git_path":
        manifest["files"][0]["git_path"] = _FENCED
    else:
        manifest["frontier"] = {"prices": {"path": _FENCED, "last_date": "2026-01-02"}}


@pytest.mark.parametrize("where", ["path", "git_path", "frontier"])
@pytest.mark.parametrize("command", ["check", "census", "materialize", "build"])
def test_every_command_refuses_a_manifest_that_names_a_private_path(
    tmp_path, command, where, capsys
):
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    m = json.loads(out.read_text(encoding="utf-8"))
    _carry_private(m, where)
    before = json.dumps(m)
    out.write_text(before, encoding="utf-8")
    capsys.readouterr()
    if command == "build":
        assert _build(root, out) == 2
        message = capsys.readouterr().err
        assert "already carries 1 private path(s)" in message
        assert out.read_text(encoding="utf-8") == before
    else:
        with pytest.raises(SystemExit) as exc:
            dm.main([command, "--root", str(root), "--manifest", str(out)])
        message = str(exc.value)
        assert "carries 1 private path(s)" in message
    assert "positions" not in message


@pytest.mark.parametrize("command", ["build", "check", "census", "materialize"])
@pytest.mark.parametrize("folder", ["data_processed/ibkr", "pm-private/copy", "IBKR export"])
def test_no_command_takes_a_root_in_a_private_folder(tmp_path, command, folder):
    root = tmp_path / folder
    _write(root, _PUBLIC)
    out = tmp_path / "m.json"
    where = "--out" if command == "build" else "--manifest"
    with pytest.raises(SystemExit) as exc:
        dm.main([command, "--root", str(root), where, str(out)])
    assert "refused" in str(exc.value) and folder.split("/")[-1] not in str(exc.value)
    assert not out.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
def test_a_junction_to_a_private_folder_is_not_a_root(tmp_path):
    winapi = pytest.importorskip("_winapi")
    _write(tmp_path / "data_processed" / "ibkr", _PUBLIC)
    junction = tmp_path / "plain"
    winapi.CreateJunction(str(tmp_path / "data_processed" / "ibkr"), str(junction))
    try:
        with pytest.raises(SystemExit):
            _build(junction, tmp_path / "m.json")
    finally:
        os.rmdir(junction)  # removes the junction only, never its target


@pytest.mark.skipif(
    not (_REPO / "data" / "DATA_MANIFEST.json").exists(), reason="manifest not committed"
)
def test_the_committed_manifest_passes_both_locks():
    m = dm.load_manifest(_REPO / "data" / "DATA_MANIFEST.json")  # refuses a private path
    assert m["files"]
    assert [f["path"] for f in m["files"] if not dm._is_listed(f["path"], folder=False)] == []
