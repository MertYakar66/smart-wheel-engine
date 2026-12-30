"""scripts/data_manifest.py — the private-files guard, on temporary roots only.

D40 point 19 holds every ``build`` back until the walker skips account folders and
credential-named files, "with a test that proves it". These are the tests.

- **The list.** ``build`` and ``check --extra`` look only into the folders ``LISTED``
  names; today's rows are all in them.
- **The names.** ``private_reason`` knows the usual forms of account and credential names,
  not every one, and their usual copies and packed files, and leaves most ordinary data
  names alone.
- **Links.** The search for files follows no symbolic link and no junction.
- **What is said.** Counts by reason, never a name.
- **What is refused.** A manifest that names a private path, holds an account id among its
  Drive or frontier values, or has a frontier date that is not a real one or a git source
  that is not a 40-character commit id, to write or to use; a root in an account folder it
  knows; and a rebuild over a list that is there but cannot be read.

The names and folders the guard knows are written out here once more, on purpose: a name that
goes missing from the script then fails a test, unless another rule covers it.

Every root is made under a temporary folder and passed with ``--root``, and every manifest
is written with ``--out``: no test reads the machine's own ``SWE_DATA_ROOT`` (one sets it to a
temporary folder) or writes the committed manifest.
The account ids are made at run time from two halves, so no account-shaped text sits in the
repository.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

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
    "data_raw/yfinance/options/2025-11-22_ABBV.csv": b"strike,bid\n100,1.0\n",
    "data_processed/trade_universe/universe.csv": b"ticker\nAAPL\n",
}
_PRIVATE = {
    # in listed folders: the names keep them out
    "data/bloomberg/ibkr/positions.csv": b"synthetic\n",  # a folder, never entered
    "data_raw/ohlcv/accounts/summary.csv": b"synthetic\n",  # a folder, never entered
    f"data_raw/ohlcv/{_ID}_2026.csv": b"synthetic\n",
    "data/bloomberg/AccountStatement.csv": b"synthetic\n",
    "data/bloomberg/secrets/notes.csv": b"synthetic\n",  # a folder, never entered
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


def _build(root: Path, out: Path, *options: str) -> int:
    return dm.main(["build", "--root", str(root), "--out", str(out), *options])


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
        # the ticker's price files are let through in their stores only, by their exact names
        "data/bloomberg/IBKR.csv",
        "data_archive/claude-daybot-bloomberg-pull/data_raw/ohlcv/IBKR.csv",
        "data_raw/ohlcv/ibkr.csv",
        "data_raw/ohlcv/IBKR_2026.csv",
        "data_raw/ohlcv/IBKR/x.csv",
        "data_raw/ohlcv/old/FLEX.csv",
        "data_raw/ohlcv/2025-11-22_IBKR.xml",
        "data/features/regime/ticker=IBKR/positions.csv",
        # an account word grown together with another, or shortened
        "data/bloomberg/accountbalance.csv",
        "data/bloomberg/mypositions.csv",
        "data/bloomberg/realized_pl.csv",
        "data/bloomberg/UnrealizedPL.csv",
        "data/bloomberg/Acct1234567.csv",
        "data/bloomberg/ibgateway.ini",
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
        # only the ticker's own file name passes in the two stores: nothing before or after it
        "data_raw/ohlcv/my_IBKR.csv",
        "data_raw/ohlcv/x2025-11-22_IBKR.csv",
        "data_raw/yfinance/options/old_2025-11-22_FLEX.csv",
        "data_raw/ohlcv/IBKR.csv_2026.csv",
        "data/features/regime/ticker=IBKR_2026/data.parquet",
        "data/p\u00f3sitions.csv",  # an accent
        # only a capital keeps the words apart
        "data/bloomberg/NAVHistory.csv",
        "data/bloomberg/TWSLog.csv",
        "data/bloomberg/IBExport.csv",
        # a whole word is an id, also when its digits could be a date
        "data/" + "U" + "20260102" + ".csv",
        # a demo id of six digits, and nine digits that only begin like a date
        "data/" + "DU" + "123456" + ".csv",
        "data_raw/ohlcv/F_" + "202601021" + ".csv",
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
        "data/server.pem.txt",
        "data/prod.env.zip",
        "data/rclone.conf.7z",
        "data/.ssh/config",
        "data/.aws/config",
        "data/KEY.json",
        "data/env.backup",
        "data/env.bak",
        "data/env (1)",
        # a key file whose own name has a dot, or no suffix at all
        "data/bloomberg/my.keys.txt",
        "data/bloomberg/my.keys",
        "data/bloomberg/my.keys.gz",
        "data/bloomberg/prod.theta-key.txt",
        "data/bloomberg/prod.theta-key",
        "data/bloomberg/prod.keyfile",
        # two words grown together: these compounds, alone or beside other words
        "data/bloomberg/mykey.txt",
        "data/bloomberg/mykeys.txt",
        "data/bloomberg/thetakey.txt",
        "data/bloomberg/thetakeys.txt",
        "data/bloomberg/THETAKEY.txt",
        "data/bloomberg/thetakey2026.csv",
        "data/bloomberg/apikey.txt",
        "data/bloomberg/privatekey.txt",
        "data/bloomberg/accesskey.txt",
        # a name that begins with a key word, a dotted .env, a copy of a key or of a tool's folder
        "data/bloomberg/keys_prod.txt",
        "data/bloomberg/key-prod",
        "data/bloomberg/.env.prod.eu",
        "data/bloomberg/server.pem (1)",
        "data/bloomberg/server.pem .bak",
        "data/bloomberg/Copy of id_rsa",
        "data/bloomberg/.ssh (1)/config",
        "data\\.ssh\\config",
        # only the ticker's own file name passes
        "data/bloomberg/KEY.csv.pem",
        "data_raw/ohlcv/my_KEY.csv",
        "data/features/regime/ticker=KEY.pem/part.parquet",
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
        # they, Interactive Brokers and Flex in the two stores of today's rows
        "data_raw/ohlcv/IBKR.csv",
        "data_raw/ohlcv/FLEX.csv",
        "data_raw/yfinance/options/2025-11-22_KEY.csv",
        "data_raw/yfinance/options/2025-11-22_KEYS.csv",
        "data_raw/yfinance/options/2025-11-22_IBKR.csv",
        "data_raw/yfinance/options/2025-11-22_FLEX.csv",
        "data/features/regime/ticker=IBKR/data.parquet",
        "data/features/regime/ticker=FLEX/data.parquet",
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
        "data/realized_plot.csv",
        "data/index_compositions.csv",
        "data/env_regime_labels.csv",
        "data/fund_realized_volatility.csv",
        "data/sp_nlp_sentiment.csv",
        # a bare 1099, or one beside a word that is not a year or a form kind, stays public
        "data/strikes_1099_bid.csv",
        "data_raw/vendor/SPX_1099_C.csv",
        "data/sp500_1099.csv",
        "data/bars_1099.csv",
        "data/form_1099.csv",
        "data_raw/vendor/SPX_1099_20500.csv",  # two strikes, not a year
        "data_raw/vendor/SPX_20500_1099.csv",
        # a word that only ends in "key", or holds a compound by chance
        "data_raw/ohlcv/WKEY.csv",
        "data_raw/yfinance/options/2025-11-22_WKEY.csv",
        "data/bloomberg/WKEY.csv",
        "data/bloomberg/monkey.csv",
        "data/bloomberg/turkey.csv",
        "data/bloomberg/keystone.csv",
        "data/bloomberg/economykeyrates.csv",
        "data/bloomberg/KEY.csv",
        "data/bloomberg/KEYS.parquet",
        # digits do not separate the key words, "env" and the names of two words
        "data/bloomberg/key2.txt",
        "data/bloomberg/env2.txt",
        "data/bloomberg/api_key2.txt",
        "data/bloomberg/realized_pl2026.csv",
        "data\\bloomberg\\KEY.csv",
        # ten digits after the letter are no account id (a time in seconds)
        "data_raw/vendor/F" + "1764547200" + ".csv",
        "data_raw/vendor/U" + "123456" + "ab.csv",
    ],
)
def test_ordinary_data_paths_are_not_private(rel):
    assert dm.private_reason(rel) is None


@pytest.mark.parametrize(
    "name",
    # the account words, each alone
    """account.csv accounts.csv acct.csv accts.csv broker.csv brokers.csv tws.csv ib.csv
    ibgateway.csv position.csv positions.csv mypositions.csv holdings.csv portfolio.csv
    portfolios.csv ledger.csv ledgers.csv balances.csv statements.csv nav.csv fills.csv
    executions.csv flexexports.csv mypnl.csv p_l.csv realized_pl.csv unrealized_pl.csv""".split()
    # the phrases, grown together or inside a longer word
    + """pmprivate.csv myibkrdata.csv interactivebrokers.csv brokerage.csv accountbalance.csv
    accountstatement.csv accountsummary.csv activitystatement.csv openposition.csv
    myflexquery.csv profitandloss.csv profitloss.csv portfolioanalyst.csv netliquidation.csv
    tradeconfirm.csv dividendsreceived.csv dividendreceived.csv taxlot.csv realizedgain.csv
    costbasis.csv washsale.csv w8ben.csv""".split()
    # the tax forms
    + """1099-b.pdf 1099-div.pdf 1099-int.pdf 1099-misc.pdf 1099-oid.pdf 1099-composite.pdf
    1099-k.pdf 1099-nec.pdf 1099-r.pdf 1099-s.pdf 1099-tax.pdf 1099_1999.pdf""".split(),
)
def test_every_account_name_is_known(name):
    assert dm.private_reason(f"data/bloomberg/{name}") == "account"


@pytest.mark.parametrize(
    "name",
    # the files and folders of tools
    """.env .env.local .netrc _netrc .pgpass .pypirc .npmrc .git-credentials .boto .ssh .aws .azure
    .gnupg .kube rclone.conf id_rsa id_dsa id_ecdsa id_ed25519""".split()
    # the suffixes
    + """server.pem server.key server.p8 server.p12 server.pfx server.jks server.keystore
    server.kdbx server.ppk server.gpg server.age server.asc server.ovpn prod.env""".split()
    # the words
    + """mycredentials.csv mysecrets.csv mypasswords.csv mypasswd.csv mypassphrase.csv
    mytokens.csv myapikeys.csv myprivatekeys.csv myaccesskeys.csv mydbpass.csv auth.csv oauth.csv
    creds.csv rclone.csv pwd.csv jwt.csv bearer.csv cookie.csv cookies.csv kubeconfig.csv
    api_key_prod.csv private_key_prod.csv access_key_prod.csv auth_key_prod.csv db_pass.csv
    theta_key.csv theta_keys.csv theta_keyfile.csv key.csv keys.csv keyfile.csv env.csv""".split()
    # a copy, a backup or a packed file, by the name of its original
    + """server.pem.bak server.pem.old server.pem.orig server.pem.backup server.pem.save
    server.pem.tmp server.pem.txt server.pem.gz server.pem.zip server.pem.7z server.pem.tar
    server.pem.tgz server.pem.bz2 server.pem.xz server.pem.zst server.pem.rar server.pem~
    key_backup.json""".split()
    + ["env (1)", "env - Copy", "Copy of .pgpass"],
)
def test_every_credential_name_is_known(name):
    assert dm.private_reason(f"data/bloomberg/{name}") == "credential"


# --------------------------------------------------------------------------
# the list: which folders are looked into
# --------------------------------------------------------------------------


def test_the_list_of_folders_is_the_agreed_one():
    """A wider list is a decision, not a slip: a new store is added here and in ``LISTED``
    together, by name (D40 point 19)."""
    assert dm.LISTED == (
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
    assert dm.TICKER_STORES == ("data_raw/ohlcv", "data_raw/yfinance/options")


@pytest.mark.parametrize(
    "rel",
    [
        "data_processed/ibkr/plain.csv",
        "data_archive/drive-legacy/plain.csv",
        "data/plain.csv",
        "data/bloomberg_old/plain.csv",  # begins like a listed folder
        "data/features/regime/ticker=MSFT/part.parquet",
        "data_raw/plain.csv",
        "data_raw/ohlcv_new/plain.csv",
        "data_processed/plain.csv",
    ],
)
def test_a_folder_beside_the_listed_ones_is_not_listed(rel):
    assert not dm._is_listed(rel, folder=False)


def test_a_listed_folder_is_known_in_any_case():
    """Windows shows a folder as it was first written: "Data\\Bloomberg" is the listed one."""
    assert dm._is_listed("Data/Bloomberg/x.csv", folder=False)
    assert dm._is_listed("data/features/regime/TICKER=aapl/part.parquet", folder=False)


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


def test_a_rebuild_never_loses_a_row_in_silence(tmp_path, capsys):
    """A file that is gone stops the build and is named; ``--drop-absent`` lets it go."""
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    before = out.read_text(encoding="utf-8")
    gone = "data_raw/bloomberg/ticks/SPY_ticks.csv.gz"
    (root / gone).unlink()
    capsys.readouterr()
    assert _build(root, out) == 2
    err = capsys.readouterr().err
    assert "build refused: 1 row(s)" in err and f"LOST       {gone} (not in the root)" in err
    assert out.read_text(encoding="utf-8") == before
    assert dm.main(["build", "--root", str(root), "--out", str(out), "--drop-absent"]) == 0
    assert "dropped 1 row(s)" in capsys.readouterr().out
    assert _paths(out) == set(_PUBLIC) - {gone}


def test_drop_absent_drops_only_the_dates_of_the_files_it_drops(tmp_path, capsys):
    """Session-open reads the dates: one must not outlive its file, and no other may go with it."""
    root = _root(tmp_path, private=False)
    (_, gone), (kept_name, kept), *_ = dm.FRONTIER_FILES
    _write(root, dict.fromkeys((gone, kept), b"date,ticker,x\n2026-01-02,AAPL,1\n"))
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["frontier"]) == 2
    (root / gone).unlink()
    capsys.readouterr()
    assert _build(root, out, "--drop-absent") == 0
    assert "dropped 1 frontier date(s)" in capsys.readouterr().out
    frontier = json.loads(out.read_text(encoding="utf-8"))["frontier"]
    assert frontier == {kept_name: {"path": kept, "last_date": "2026-01-02"}}


def test_the_first_twenty_lost_rows_are_named(tmp_path, capsys):
    root = _root(tmp_path, private=False)
    ticks = [f"data_raw/bloomberg/ticks/T{n:02d}.csv" for n in range(23)]
    _write(root, dict.fromkeys(ticks, b"x\n"))
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    for rel in ticks:
        (root / rel).unlink()
    capsys.readouterr()
    assert _build(root, out) == 2
    err = capsys.readouterr().err
    assert "build refused: 23 row(s)" in err
    assert [rel for rel in ticks if f"LOST       {rel} " in err] == ticks[:20]


def _refuses_rows_behind(root: Path, out: Path, capsys) -> None:
    """The folder of a row became a link: even ``--drop-absent`` must not drop the row."""
    before = out.read_text(encoding="utf-8")
    capsys.readouterr()
    for extra in ([], ["--drop-absent"]):
        assert dm.main(["build", "--root", str(root), "--out", str(out), *extra]) == 2
        assert "slice.csv.gz (there, but behind a link or left out)" in capsys.readouterr().err
        assert out.read_text(encoding="utf-8") == before


def test_rows_behind_a_symbolic_link_stop_the_build(tmp_path, capsys):
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    deep, moved = root / "data" / "bloomberg" / "deep", tmp_path / "moved"
    deep.rename(moved)
    _link_or_skip(moved, deep)
    _refuses_rows_behind(root, out, capsys)


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
def test_rows_behind_a_junction_stop_the_build(tmp_path, capsys):
    winapi = pytest.importorskip("_winapi")
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    deep, moved = root / "data" / "bloomberg" / "deep", tmp_path / "moved"
    deep.rename(moved)
    winapi.CreateJunction(str(moved), str(deep))
    try:
        _refuses_rows_behind(root, out, capsys)
    finally:
        os.rmdir(deep)  # removes the junction only, never its target


def test_rows_behind_a_link_to_nowhere_are_not_absent(tmp_path, monkeypatch, capsys):
    """The folder of a row became a link and its target is gone. The file cannot be seen, but
    nobody dropped it: ``--drop-absent`` must not drop the row."""
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    deep = root / "data" / "bloomberg" / "deep"
    deep.rename(tmp_path / "moved")
    monkeypatch.setattr(dm, "_is_link", lambda path: Path(path) == deep)
    assert not (deep / "slice.csv.gz").exists()
    _refuses_rows_behind(root, out, capsys)


def test_drop_absent_drops_nothing_when_another_row_would_be_lost(tmp_path, monkeypatch, capsys):
    """One file is gone, another is behind a link: only the first is absent, so neither row goes."""
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    before = out.read_bytes()
    (root / "data_processed/trade_universe/universe.csv").unlink()
    monkeypatch.setattr(dm, "_is_link", lambda path: Path(path).name == "deep")
    capsys.readouterr()
    assert _build(root, out, "--drop-absent") == 2
    assert "build refused: 2 row(s)" in capsys.readouterr().err
    assert out.read_bytes() == before


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
def test_rows_behind_a_junction_to_nowhere_are_not_absent(tmp_path, capsys):
    winapi = pytest.importorskip("_winapi")
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    deep, moved = root / "data" / "bloomberg" / "deep", tmp_path / "moved"
    deep.rename(moved)
    winapi.CreateJunction(str(moved), str(deep))
    moved.rename(tmp_path / "gone")
    try:
        assert not (deep / "slice.csv.gz").exists()
        _refuses_rows_behind(root, out, capsys)
    finally:
        os.rmdir(deep)  # removes the junction only


@pytest.mark.parametrize("linked", ["file", "folder"])
def test_the_frontier_is_never_read_through_a_link(tmp_path, monkeypatch, linked):
    """The dated file, or a folder on the way to it, is a link: its date is not taken."""
    root = _root(tmp_path, private=False)
    dated = root / dm.FRONTIER_FILES[0][1]
    link = dated if linked == "file" else dated.parent
    assert dm.last_date_of(dated) == "2026-01-02"
    monkeypatch.setattr(dm, "_is_link", lambda path: Path(path) == link)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    assert "frontier" not in json.loads(out.read_text(encoding="utf-8"))


def test_a_junction_is_known_without_isjunction(tmp_path, monkeypatch):
    """Python 3.11 has no os.path.isjunction: the reparse tag tells a junction."""
    plain = tmp_path / "plain"
    plain.mkdir()
    junction = tmp_path / "junction"
    with monkeypatch.context() as m:
        m.delattr(os.path, "isjunction", raising=False)
        m.setattr(os.path, "islink", lambda path: False)
        assert not dm._is_link(str(plain))
        assert not dm._is_link(str(tmp_path / "absent"))
        real = os.lstat
        tagged = SimpleNamespace(st_reparse_tag=dm.JUNCTION_TAG)
        m.setattr(os, "lstat", lambda path: tagged if Path(path) == junction else real(path))
        assert dm._is_link(str(junction))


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
    """If the walker ever let a path through whose name the guard knows, build writes
    nothing. The list before is a good one and loses no row, so only this second lock can
    stop the build."""
    root = _root(tmp_path)
    out = tmp_path / "m.json"
    walk = dm.iter_root_files
    assert _build(root, out) == 0
    before = out.read_bytes()
    leak = "data_processed/ibkr/positions.csv"

    def leaky_walk(root_, left_out=None, rows=()):
        yield from walk(root_, left_out, rows)
        yield leak, root_ / leak

    monkeypatch.setattr(dm, "iter_root_files", leaky_walk)
    capsys.readouterr()
    assert _build(root, out) == 2
    captured = capsys.readouterr()
    assert "build refused: the new list would carry 1 private path(s)" in captured.err
    assert "positions" not in captured.out + captured.err
    assert out.read_bytes() == before


@pytest.mark.parametrize("day", ["2026-02-30", "2026-99-99", "abcd-ef-gh"])
def test_build_refuses_to_write_a_date_that_is_not_a_real_one(tmp_path, day, capsys):
    """The last date is read from a data file: one that is no real date never reaches the list."""
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    before = out.read_bytes()
    _write(root, {dm.FRONTIER_FILES[0][1]: f"date,close\n2026-01-02,1\n{day},2\n".encode()})
    capsys.readouterr()
    assert _build(root, out) == 2
    captured = capsys.readouterr()
    assert "the new list would carry 1 frontier date(s)" in captured.err
    assert day not in captured.out + captured.err
    assert out.read_bytes() == before


# --------------------------------------------------------------------------
# build over a list that is there but cannot be read: it stops, and changes nothing
# --------------------------------------------------------------------------


def _list_bytes(**changes) -> bytes:
    row = {"path": "data/bloomberg/x.csv", "size": 1, "sha256": "0" * 64, "group": "bloomberg"}
    manifest = {"schema": dm.SCHEMA, "note": f"kept by {_ID}", "files": [row], **changes}
    return json.dumps({k: v for k, v in manifest.items() if v != "left out"}).encode()


_DAMAGED = {
    "empty": b"",
    "broken JSON": b'{"schema": 2, "note": "' + _ID.encode(),
    "cut in half": _list_bytes()[:90],
    "a merge conflict": b"<<<<<<< HEAD\n" + _list_bytes() + b"\n=======\n",
    "UTF-16": _list_bytes().decode().encode("utf-16"),
    "not UTF-8": _list_bytes().replace(b"kept", b"k\xe9pt"),
    "nested without end": b"[" * 200_000,
    "a list": b"[" + _list_bytes() + b"]",
    "a text": json.dumps(_ID).encode(),
    "null": b"null",
    "an older schema": _list_bytes(schema=1),
    "a newer schema": _list_bytes(schema=3),
    "a schema that is a text": _list_bytes(schema=_ID),
    "the right schema as a text": _list_bytes(schema="2"),
    "no schema": _list_bytes(schema="left out"),
    "no files": _list_bytes(files="left out"),
    "files is null": _list_bytes(files=None),
    "files is an object": _list_bytes(files={"path": "data/bloomberg/x.csv"}),
    "a row that is a text": _list_bytes(files=["data/bloomberg/x.csv"]),
    "a row without a path": _list_bytes(files=[{"path": "data/bloomberg/x.csv"}, {"size": 1}]),
    "a path that is null": _list_bytes(files=[{"path": None}]),
    "a path that is empty": _list_bytes(files=[{"path": ""}]),
    # a rebuild would keep the last of two rows for one file, and lose the first one's git source
    "a row twice": _list_bytes(files=[{"path": "data/bloomberg/x.csv"}] * 2),
    "two rows for one file": _list_bytes(
        files=[
            {"path": "data/bloomberg/x.csv", "git_source": "a" * 40},
            {"path": "data/bloomberg/y.csv"},
            {"path": "data/bloomberg/x.csv"},
        ]
    ),
    # Python's reader keeps the last of two parts with one name: the first part's rows would be
    # lost, and an account id in it never seen
    "two lists of rows": b'{"files": [{"path": "data/bloomberg/y.csv"}], ' + _list_bytes()[1:],
    "a Drive name twice": _list_bytes(drive={"a": "folder-id"}).replace(
        b'{"a": ', b'{"a": "' + _ID.encode() + b'", "a": '
    ),
    "drive is a text": _list_bytes(drive=_ID),
    "drive is a list": _list_bytes(drive=[_ID]),
    "git_sources is a text": _list_bytes(git_sources="0" * 40),
    "git_sources is a list": _list_bytes(git_sources=["0" * 40]),
    "frontier is a text": _list_bytes(frontier="2026-01-02"),
    "frontier is a list": _list_bytes(frontier=["2026-01-02"]),
}


def _refuses_the_damaged_list(root: Path, out: Path, capsys, *options: str) -> None:
    capsys.readouterr()
    assert _build(root, out, *options) == 2
    captured = capsys.readouterr()
    assert "build refused" in captured.err and "is left as it was" in captured.err
    assert "Restore it" in captured.err and "do not delete it" in captured.err
    assert _ID not in captured.out + captured.err


@pytest.mark.parametrize("options", [[], ["--drop-absent"]], ids=["plain", "drop-absent"])
@pytest.mark.parametrize("damage", _DAMAGED)
def test_build_stops_at_a_list_it_cannot_read(tmp_path, damage, options, capsys):
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    out.write_bytes(_DAMAGED[damage])
    _refuses_the_damaged_list(root, out, capsys, *options)
    assert out.read_bytes() == _DAMAGED[damage]


@pytest.mark.parametrize("denied", [["open"], ["open", "lstat"]], ids=["open", "open and look"])
def test_build_stops_at_a_list_it_may_not_open(tmp_path, monkeypatch, denied, capsys):
    """The list is there, and this user may not read it, or may not even see that it is there."""
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    out.write_bytes(_list_bytes())

    def denying(real):
        def call(path, *args, **kwargs):
            if str(path) == str(out):
                raise PermissionError(13, "denied")
            return real(path, *args, **kwargs)

        return call

    with monkeypatch.context() as m:
        m.setattr(dm, "open", denying(open), raising=False)
        if "lstat" in denied:
            m.setattr(os, "lstat", denying(os.lstat))
        _refuses_the_damaged_list(root, out, capsys)
    assert out.read_bytes() == _list_bytes()


def test_build_stops_when_a_folder_stands_in_the_lists_place(tmp_path, capsys):
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    out.mkdir()
    _refuses_the_damaged_list(root, out, capsys)
    assert out.is_dir() and not list(out.iterdir())


def test_build_stops_at_a_list_that_is_a_link_to_nowhere(tmp_path, capsys):
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    _link_or_skip(tmp_path / "gone.json", out)
    _refuses_the_damaged_list(root, out, capsys)
    assert not (tmp_path / "gone.json").exists()


def test_the_new_list_is_whole_before_the_old_one_is_opened(tmp_path, monkeypatch):
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    before = out.read_bytes()
    monkeypatch.setattr(dm, "_counts", lambda files: {"x": object()})  # JSON cannot hold it
    with pytest.raises(TypeError):
        _build(root, out)
    assert out.read_bytes() == before


def test_build_starts_a_list_when_there_is_none(tmp_path):
    """No list yet, in a folder that is not there yet either; then a list without rows."""
    out = tmp_path / "new" / "m.json"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _build(empty, out) == 0
    assert _paths(out) == set()
    assert _build(_root(tmp_path, private=False), out) == 0
    assert _paths(out) == set(_PUBLIC)


@pytest.mark.parametrize("damage", _DAMAGED)
@pytest.mark.parametrize("command", ["check", "census", "materialize"])
def test_no_command_uses_a_list_it_cannot_read(tmp_path, command, damage, capsys):
    out = tmp_path / "m.json"
    out.write_bytes(_DAMAGED[damage])
    with pytest.raises(SystemExit) as exc:
        dm.main([command, "--root", str(tmp_path), "--manifest", str(out)])
    captured = capsys.readouterr()
    assert str(exc.value).startswith("manifest ")
    assert _ID not in str(exc.value) + captured.out + captured.err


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


@pytest.mark.parametrize("top", ["data", "data_raw", "data_processed", "data_archive"])
def test_a_top_folder_that_is_a_link_is_not_followed(tmp_path, monkeypatch, top, capsys):
    root = _root(tmp_path, private=False)
    _write(root, {"data_archive/data-drive-migration/x.csv": b"x\n"})
    monkeypatch.setattr(dm, "_is_link", lambda path: Path(path) == root / top)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    left = _paths(out)
    assert left and not any(rel.startswith(top + "/") for rel in left)
    assert "link 1" in capsys.readouterr().out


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
    elif where == "git_source":
        manifest["files"][0]["git_source"] = f"git:{_ID}-positions"
    elif where == "git_sources":
        manifest["git_sources"] = {f"git:{_ID}-positions": "0" * 40}
    elif where == "frontier key":
        last = {"path": "data/bloomberg/sp500_ohlcv.csv", "last_date": "2026-01-02"}
        manifest["frontier"] = {f"positions {_ID}": last}
    elif where == "drive":
        manifest["drive"] = {f"positions of {_ID}": "folder-id"}
    elif where == "drive, a bold U":
        manifest["drive"] = {"positions of \U0001d414" + "1234567": "folder-id"}
    elif where == "frontier path in a list":
        manifest["frontier"] = {"prices": {"path": [f"positions/{_ID}"], "last_date": "2026-01-02"}}
    else:
        manifest["frontier"] = {"prices": {"path": _FENCED, "last_date": "2026-01-02"}}


@pytest.mark.parametrize(
    "where",
    ["path", "git_path", "git_source", "git_sources", "frontier", "frontier key", "drive"]
    + ["drive, a bold U", "frontier path in a list"],
)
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
        assert _build(root, out, "--drop-absent") == 2  # no way around it
        assert out.read_text(encoding="utf-8") == before
    else:
        with pytest.raises(SystemExit) as exc:
            dm.main([command, "--root", str(root), "--manifest", str(out)])
        message = str(exc.value)
        assert "carries 1 private path(s)" in message
    assert "positions" not in message


_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_DAY = {"path": "data/bloomberg/sp500_ohlcv.csv", "last_date": "2026-01-02"}


def _refuses_values(tmp_path: Path, capsys, command: str, changes: dict, kind: str) -> None:
    """``command`` refuses a good list with ``changes``, says ``kind`` and leaves the list."""
    root = _root(tmp_path, private=False)  # its price file has a good date of its own
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    m = json.loads(out.read_text(encoding="utf-8")) | changes
    out.write_text(json.dumps(m), encoding="utf-8")
    before = out.read_bytes()
    capsys.readouterr()
    if command == "build":
        assert _build(root, out) == 2
        assert _build(root, out, "--drop-absent") == 2  # no way around it
        text = ""
    else:
        with pytest.raises(SystemExit) as exc:
            dm.main([command, "--root", str(root), "--manifest", str(out)])
        text = str(exc.value)
    captured = capsys.readouterr()
    text += captured.out + captured.err
    assert f"carries 1 {kind}" in text
    assert out.read_bytes() == before
    for value in _texts_of(changes):
        assert value not in text


def _texts_of(value) -> list[str]:
    """The values the message must not show; ordinary words of the message are not values."""
    if isinstance(value, dict):
        return [t for v in value.values() for t in _texts_of(v)]
    if isinstance(value, list):
        return [t for v in value for t in _texts_of(v)]
    return [str(value)] if len(str(value).strip()) > 4 else []


_COMMANDS = pytest.mark.parametrize("command", ["build", "check", "census", "materialize"])


@_COMMANDS
@pytest.mark.parametrize(
    "account",
    [_ID, _PAPER_ID.lower(), f"store of {_FA_ID}", _DEMO_FA_ID, "\U0001d414" + "1234567"],
    ids=["plain", "small letters", "in a text", "demo advisor", "a bold U"],
)
@pytest.mark.parametrize(
    "place",
    ["drive", "drive list", "drive nested", "drive nested name"]
    + ["frontier field", "frontier nested", "frontier nested name"],
)
def test_every_command_refuses_an_account_id_as_a_value(tmp_path, command, account, place, capsys):
    changes = {
        "drive": {"drive": {"data/bloomberg": account}},
        "drive list": {"drive": {"data/bloomberg": ["folder-id", account]}},
        "drive nested": {"drive": {"data/bloomberg": {"ids": [{"of": account}]}}},
        "drive nested name": {"drive": {"data/bloomberg": {account: "folder-id"}}},
        "frontier field": {"frontier": {"prices": {**_DAY, "note": account}}},
        "frontier nested": {"frontier": {"prices": {**_DAY, "from": [{"x": account}]}}},
        "frontier nested name": {"frontier": {"prices": {**_DAY, "from": {account: 1}}}},
    }[place]
    _refuses_values(tmp_path, capsys, command, changes, "account id(s) as a value")


@_COMMANDS
@pytest.mark.parametrize(
    "day",
    [
        "20260102",  # Python's own reader takes these two
        "2026-W01-1",
        "2026-02-30",
        "2026-13-01",
        "0000-01-01",
        "2026-1-2",
        " 2026-01-02",
        "2026-01-02\n",
        "2026-01-02T00:00:00",
        "２０２６-01-02",  # full-width digits
        "yesterday",
        "",
        None,
        20260102,
        ["2026-01-02"],
    ],
)
def test_every_command_refuses_a_date_that_is_not_a_real_one(tmp_path, command, day, capsys):
    """``build`` too, though the price file in the root has a good date to put in its place."""
    changes = {"frontier": {"prices": {**_DAY, "last_date": day}}}
    _refuses_values(tmp_path, capsys, command, changes, "frontier date(s)")


@_COMMANDS
@pytest.mark.parametrize(
    "frontier",
    [
        {"prices": {"path": "data/bloomberg/sp500_ohlcv.csv"}},
        {"prices": "2026-01-02"},
    ],
    ids=["no date", "a text in place of a dataset"],
)
def test_every_command_refuses_a_frontier_without_dates(tmp_path, command, frontier, capsys):
    _refuses_values(tmp_path, capsys, command, {"frontier": frontier}, "frontier date(s)")


@_COMMANDS
@pytest.mark.parametrize(
    "commit",
    [
        _ID,
        "main",
        _COMMIT[:39],
        _COMMIT + "0",
        "0" * 64,
        _COMMIT[:12],
        _COMMIT.upper(),
        _COMMIT + "\n",
        "g" + _COMMIT[1:],
        "",
        None,
        1234567,
        int("1" * 40),
        [_COMMIT],
    ],
)
def test_every_command_refuses_a_git_source_that_is_no_commit(tmp_path, command, commit, capsys):
    changes = {"git_sources": {"git:main": commit}}
    _refuses_values(tmp_path, capsys, command, changes, "git source(s)")


def test_each_kind_of_fault_is_counted_and_none_is_shown(tmp_path, capsys):
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    m = json.loads(out.read_text(encoding="utf-8"))
    m["files"][0]["git_path"] = _FENCED
    m["drive"] = {"a": _ID, "b": [_PAPER_ID]}
    m["frontier"] = {
        "prices": {**_DAY, "last_date": _FA_ID},
        "iv": {**_DAY, "last_date": "20260102"},
    }
    m["git_sources"] = {"git:main": _DEMO_FA_ID}
    out.write_text(json.dumps(m), encoding="utf-8")
    capsys.readouterr()
    assert _build(root, out) == 2
    err = capsys.readouterr().err
    assert (
        "already carries 1 private path(s), 3 account id(s) as a value, 2 frontier date(s)" in err
    )
    assert "1 git source(s)" in err
    for value in (_ID, _PAPER_ID, _FA_ID, _DEMO_FA_ID, "20260102", "positions"):
        assert value not in err


def test_good_values_are_used_and_kept(tmp_path):
    """A commit id that holds an account-shaped run by chance is a commit id: about one in
    seventeen does. A date may be an old one. Empty and absent parts are no fault."""
    root = _root(tmp_path, private=False)
    out = tmp_path / "m.json"
    assert _build(root, out) == 0
    m = json.loads(out.read_text(encoding="utf-8"))
    by_chance = "f" + "1234567" + "a" + _COMMIT[:31]
    assert dm._has_account_id(by_chance)
    m["git_sources"] = {"git:main": _COMMIT, "git:old": by_chance}
    m["drive"] = {"data/bloomberg": "1xpRvaQglsmcUuTKgVKHR39_3H-vbdIFh", "none": None, "n": 1}
    m["frontier"]["iv"] = {
        "path": "data/bloomberg/sp500_vol_iv_full.csv",
        "last_date": "2024-02-29",
    }
    m["frontier"]["old"] = {"path": "data/bloomberg/old.csv", "last_date": "1999-12-31"}
    out.write_text(json.dumps(m), encoding="utf-8")
    for command in ("check", "census", "materialize"):
        assert dm.main([command, "--root", str(root), "--manifest", str(out)]) == 0
    assert _build(root, out) == 0
    after = json.loads(out.read_text(encoding="utf-8"))
    for part in ("git_sources", "drive", "frontier"):
        assert after[part] == m[part]
    m |= {"git_sources": None, "drive": None, "frontier": None}
    out.write_text(json.dumps(m), encoding="utf-8")
    assert dm.main(["check", "--root", str(root), "--manifest", str(out)]) == 0
    assert _build(root, out) == 0


@pytest.mark.parametrize("folder", ["ledger", "fills", "accounting", "flexible", "My Drive"])
def test_an_ordinary_folder_name_is_a_root(tmp_path, folder):
    root = tmp_path / folder
    _write(root, _PUBLIC)
    assert _build(root, tmp_path / "m.json") == 0


@pytest.mark.parametrize("command", ["build", "check", "census", "materialize"])
@pytest.mark.parametrize(
    "folder",
    ["data_processed/ibkr", "pm-private/copy", "IBKR export", "account", "accounts"]
    + ["flex_exports", "FlexExports", _ID],
)
def test_no_command_takes_a_root_in_a_private_folder(tmp_path, command, folder):
    root = tmp_path / folder
    _write(root, _PUBLIC)
    out = tmp_path / "m.json"
    where = "--out" if command == "build" else "--manifest"
    with pytest.raises(SystemExit) as exc:
        dm.main([command, "--root", str(root), where, str(out)])
    assert "refused" in str(exc.value) and folder.split("/")[-1] not in str(exc.value)
    assert not out.exists()


@pytest.mark.parametrize("command", ["build", "check", "census", "materialize"])
def test_a_private_root_is_refused_from_the_environment_too(tmp_path, monkeypatch, command):
    _write(tmp_path / "pm-private", _PUBLIC)
    monkeypatch.setenv("SWE_DATA_ROOT", str(tmp_path / "pm-private"))
    out = tmp_path / "m.json"
    where = "--out" if command == "build" else "--manifest"
    with pytest.raises(SystemExit) as exc:
        dm.main([command, where, str(out)])
    assert "refused" in str(exc.value) and "pm-private" not in str(exc.value)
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
    m = dm.load_manifest(_REPO / "data" / "DATA_MANIFEST.json")  # refuses any fault
    rows = m["files"]
    assert len(rows) == sum(g["files"] for g in m["counts"].values()) > 0
    assert [f["path"] for f in rows if not dm._is_listed(f["path"], folder=False)] == []
    named = [f[key] for f in rows for key in ("path", "git_path") if key in f]
    named += [f["path"] for f in m["frontier"].values()]
    assert len(named) > len(rows) + 1  # the archive rows' git_path and the frontier are in
    assert [rel for rel in named if dm.private_reason(rel)] == []
    assert m["git_sources"] and m["drive"] and m["frontier"]  # the values were there to check
