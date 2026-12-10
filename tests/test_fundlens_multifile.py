"""One Advisor Workstation export per data set, merged by ticker."""
import hashlib
import json
from pathlib import Path

import openpyxl
import pytest

from zenith.fundlens.engine import run
from zenith.fundlens.ingest import load_dataset
from zenith.fundlens.quality import QualityLog
from zenith.fundlens.results import results_dict

TICK = ["AAAX", "BBBX", "CCCX", "DDDX", "EEEX", "FFFX", "GGGX"]


def write_export(path, data_set, header, rows, bench):
    """Export layout: title block, Name/Ticker header, data, 'Average' dash row, Benchmark row, (c) footer."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "MSEXP123.xls"
    ws.append(["TEST LIST", "US Mutual Fund Universe", data_set, "  For advisor use only.  ", "Print Date 10-22-2026"])
    ws.append(["", "", "Ranked by:", "ascending", "Name"])
    ws.append([])
    ws.append(["Name", "Ticker"] + header)
    for r in rows:
        ws.append(r)
    ws.append(["Average:"])
    ws.append(["-"] * (len(header) + 2))
    ws.append(["Benchmark:"])
    ws.append(["S&P 500 (TR) (1970)", "-"] + bench)
    ws.append(["©2026 Morningstar. All Rights Reserved."])
    wb.save(path)
    return path


def make_files(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    ret = write_export(d / "returns.xlsx", "Annualized Returns Monthly",
                       ["Tot Ret 12 Mo (mo-end)", "Tot Ret 3 Yr Annlzd (mo-end)", "Tot Ret 5 Yr Annlzd (mo-end)", "Price"],
                       [[f"Fund {t}", t, 10 + i, 8 + i, 6 + i * 0.5, 20 + i] for i, t in enumerate(TICK)], [15.7, 22.9, 13.8, "-"])
    risk = write_export(d / "risk.xlsx", "Risk Analysis",
                        ["Sharpe Ratio 3 Yr", "Standard Deviation 3 Yr", "Price (mo-end)"],
                        [[f"Fund {t}", t, 0.5 + i * 0.05, 15 - i * 0.2, 19 + i] for i, t in enumerate(TICK)], [1.37, 12.4, "-"])
    sec = write_export(d / "sectors.xlsx", "Sector Exposure", ["Technology", "Financial Services", "Healthcare"],
                       [[f"Fund {t}", t, 20 + i * 4, 18 - i, 12] for i, t in enumerate(TICK)], [40.45, 11.2, 9.26])
    med = write_export(d / "medalist.xlsx", "Medalist Rating Input Data",
                       ["Average Brand Longest Manager Tenure - Ranked - Active People Pillar",
                        "Average Brand Longest Manager Tenure - Ranked - Parent Pillar"],
                       [[f"Fund {t}", t, 0.1 + i * 0.05, 0.2 + i * 0.05] for i, t in enumerate(TICK)], ["-", "-"])
    return [ret, risk, sec, med]


def test_bottom_benchmark_metadata_and_no_false_conflicts(tmp_path):
    log = QualityLog()
    ds = load_dataset(make_files(tmp_path / "in"), log)
    assert len(ds.df) == 7 and ds.df["name"].notna().all()
    assert ds.benchmark_name == "S&P 500 (TR) (1970)"
    assert ds.benchmark["sharpe_3y"] == 1.37 and ds.benchmark["sec_technology"] == 40.45
    assert {p["kind"] for p in ds.pages} == {"Annualized Returns Monthly", "Risk Analysis", "Sector Exposure",
                                             "Medalist Rating Input Data"}
    assert all(p["print_date"] == "10-22-2026" for p in ds.pages) and ds.list_name == "TEST LIST"
    # people vs parent tenure ranks and current vs month-end price are distinct data points
    assert ds.df.at["BBBX", "med_brand_tenure_rk"] == pytest.approx(0.15)
    assert ds.df.at["BBBX", "med_parent_tenure_rk"] == pytest.approx(0.25)
    assert ds.df.at["BBBX", "price_now"] == 21 and ds.df.at["BBBX", "price_mo"] == 20
    assert not [e for e in log.entries if "differs between input files" in e.message]


def test_conflicts_are_summarised_once_per_column(tmp_path):
    files = make_files(tmp_path / "in")
    extra = write_export(tmp_path / "in" / "zz_returns_v2.xlsx", "Annualized Returns Monthly",
                         ["Tot Ret 12 Mo (mo-end)"], [[f"Fund {t}", t, 99.0] for t in TICK], [15.7])
    log = QualityLog()
    ds = load_dataset(files + [extra], log)
    msgs = [e for e in log.entries if "differs between input files" in e.message]
    assert len(msgs) == 1 and "for 7 fund(s)" in msgs[0].message
    assert ds.df.at["AAAX", "nav_ret_12m"] == 10              # first file in name order wins


def test_result_does_not_depend_on_file_order(tmp_path):
    files = make_files(tmp_path / "in")

    def digest(paths):
        res = results_dict(run(paths)[0])
        return hashlib.sha256(json.dumps(res["funds"], sort_keys=True, default=str).encode()).hexdigest()
    assert digest(files) == digest(list(reversed(files)))


def test_sector_active_weights_and_themes(tmp_path):
    c = run(make_files(tmp_path / "in"))[0]
    assert c.df.at["AAAX", "sec_technology_active"] == pytest.approx(20 - 40.45)
    assert c.df.at["AAAX", "sector_under"] == "Technology"
    assert c.df.at["AAAX", "sector_tilt"] == "Financial Services"


MIXED = [("DIAL", "ETF"), ("ESIIX", "MF"), ("XAGG", "ETF"), ("HDBIX", "MF")]


def write_all_securities(path, data_set, header, values, funds=MIXED):
    """'All Securities Universe' export: the ticker column is headed 'Identifier', and a 'Type' column says ETF / MF."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["BOND ETFS + MFS", "All Securities Universe", data_set, "  For advisor use only.  ", "Print Date 12-09-2026"])
    ws.append(["", "", "Ranked by:", "ascending", "Name"])
    ws.append([])
    ws.append(["Name", "Identifier", "Type"] + header)
    for i, (t, typ) in enumerate(funds):
        ws.append([f"Fund {t}", t, typ] + values(i))
    ws.append(["Aggregate:"])
    ws.append(["-"] * (len(header) + 3))
    ws.append(["Average:"])
    ws.append(["-"] * (len(header) + 3))
    wb.save(path)
    return path


def all_securities_files(d: Path, funds=MIXED):
    d.mkdir(parents=True, exist_ok=True)
    ret = write_all_securities(d / "returns.xlsx", "Annualized Returns Monthly",
                               # this universe's names: 'NAV Tot Ret' not 'Tot Ret', 'NAV Standard Deviation', ...
                               ["NAV Tot Ret 12 Mo (mo-end)", "NAV Tot Ret 3 Yr Annlzd (mo-end)", "Mkt Tot Ret 3 Yr Annlzd (mo-end)",
                                "NAV %  Rank Cat/Industry 3 Yr (mo-end)", "NAV Standard Deviation 3 Yr ", "Sharpe Ratio 3 Yr"],
                               lambda i: [1 + i, 5 + i * 0.5, 5.1 + i * 0.5, 80 - i * 20, 6 - i * 0.5, 0.2 + i * 0.1], funds)
    # credit-quality columns look like tickers (AAA, AA, A, BBB, BB, B) and outnumber the 4 funds below
    bond = write_all_securities(d / "bond.xlsx", "Bond Portfolio Analysis",
                                ["Yield 12 Mo", "SEC  Yield", "Average Effective Duration", "Average Credit Quality",
                                 "AAA", "AA", "A", "BBB", "BB", "B", "Below B", "Government % Net", "Corporate % Net"],
                                lambda i: [5 + i, 4.5 + i, 4 + i, ["BBB", "BB", "A", "BB"][i % 4],
                                           10, 20, 15, 25, 20 - i, 5, 5, 30, 40], funds)
    return [ret, bond]


def test_identifier_column_with_mixed_etfs_and_mutual_funds(tmp_path):
    log = QualityLog()
    ds = load_dataset(all_securities_files(tmp_path / "in"), log)
    assert sorted(ds.df.index) == sorted(t for t, _ in MIXED)            # no AAA/BBB ghost funds
    assert all("funds in rows" in lay for lay in ds.layouts)
    assert ds.df.at["DIAL", "vehicle"] == "ETF" and ds.df.at["ESIIX", "vehicle"] == "MF"
    assert ds.df.at["XAGG", "name"] == "Fund XAGG"
    assert "identifier" not in ds.unmapped
    assert ds.df.at["XAGG", "nav_ret_3y"] == 6.0 and ds.df.at["XAGG", "mkt_ret_3y"] == 6.1
    assert ds.df.at["XAGG", "nav_rank_cat_3y"] == 40 and ds.df.at["XAGG", "std_dev_3y"] == 5.0
    c = run(all_securities_files(tmp_path / "in2"))[0]
    assert c.vehicle == "ETFs & Mutual Funds"
    assert len(c.ranked) == 4


def test_identifier_column_etf_only(tmp_path):
    etfs = [(t, "ETF") for t in ("DIAL", "XAGG", "BINC", "JIII")]
    c = run(all_securities_files(tmp_path / "in", etfs))[0]
    assert sorted(c.df.index) == sorted(t for t, _ in etfs)
    assert c.vehicle == "ETFs" and len(c.ranked) == 4


def test_bond_portfolio_fields_and_fixed_income_profile(tmp_path):
    c = run(all_securities_files(tmp_path / "in"), profile="fixed_income")[0]
    df = c.df
    # DIAL is fund 0: SEC yield 4.5, duration 4, BBB, BB 20 + B 5 + below B 5 = 30% below investment grade
    assert df.at["DIAL", "sec_yield"] == 4.5 and df.at["DIAL", "eff_duration"] == 4
    assert df.at["DIAL", "avg_credit_quality"] == "BBB" and df.at["DIAL", "credit_score"] == 9
    assert df.at["DIAL", "cq_aaa"] == 10 and df.at["DIAL", "fi_government"] == 30
    assert df.at["DIAL", "below_ig_pct"] == 30 and df.at["ESIIX", "below_ig_pct"] == 29
    # both bond pillars are scored, with lower duration / better credit = better
    ps = c.scores.pillar_scores
    assert {"income", "rate_credit"} <= set(ps.columns)
    assert ps.at["XAGG", "income"] > ps.at["DIAL", "income"]               # higher SEC + 12M yield
    assert ps.at["XAGG", "rate_credit"] > ps.at["HDBIX", "rate_credit"]     # A, 6y dur vs BB, 7y dur


def test_credit_score_scale():
    from zenith.fundlens.derive import credit_score
    assert [credit_score(x) for x in ("AAA", "AA+", "AA", "A-", "BBB", "BB+", "B", "Below B")] == [1, 2, 3, 7, 9, 11, 15, 17]
    assert credit_score(" bbb ") == 9
    assert all(credit_score(x) != credit_score(x) for x in (None, "Not Rated", "AAA+", "-"))   # NaN


def test_no_ticker_column_gives_a_clear_error(tmp_path):
    from zenith.fundlens.ingest import NoFundsFound
    wb = openpyxl.Workbook()
    wb.active.append(["Name", "Fund code", "Tot Ret 12 Mo"])
    wb.active.append(["Fund A", "123", 4.0])
    wb.save(tmp_path / "x.xlsx")
    with pytest.raises(NoFundsFound, match="Ticker, Symbol or Identifier"):
        load_dataset([tmp_path / "x.xlsx"], QualityLog())


def test_unlabelled_name_column_in_paste(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append([None, None, "Ticker", "Tot Ret"])
    ws.append([None, None, None, "12 Mo (mo-end)"])
    ws.append([None, None, "-", 15.7])
    for i, t in enumerate(TICK):
        ws.append([i + 1, f"Fund {t} Inst", t, 10 + i])
    wb.save(tmp_path / "basics.xlsx")
    ds = load_dataset([tmp_path / "basics.xlsx"], QualityLog())
    assert ds.df.at["CCCX", "name"] == "Fund CCCX Inst"
    assert ds.benchmark["nav_ret_12m"] == 15.7
