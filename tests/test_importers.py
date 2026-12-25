"""Importers, including the Prism .pzfx format.

The Prism tests build files in memory so they run anywhere. The parser was
also checked against three real .pzfx files produced by Prism 6, one of them
using the XML namespace and one with replicate subcolumns.
"""
import json

import numpy as np
import pytest

from biostat.importers import read_any, read_json_table, read_prism

PLAIN = """<?xml version="1.0" encoding="UTF-8"?>
<GraphPadPrismFile PrismXMLVersion="5.00">
<Table ID="Table0" TableType="OneWay" XFormat="none" YFormat="None">
<Title>Assay 1</Title>
<YColumn Width="81" Decimals="1" Subcolumns="1"><Title>Aa</Title>
<Subcolumn><d>1</d><d>2</d><d>3</d></Subcolumn></YColumn>
<YColumn Width="81" Decimals="1" Subcolumns="1"><Title>Bb</Title>
<Subcolumn><d>100</d><d/><d>80</d></Subcolumn></YColumn>
</Table>
</GraphPadPrismFile>"""

NAMESPACED = """<?xml version="1.0" encoding="UTF-8"?>
<GraphPadPrismFile xmlns="http://graphpad.com/prism/Prism.htm" PrismXMLVersion="5.00">
<Table ID="Table0" TableType="XY" XFormat="numbers" YFormat="replicates">
<Title>Decay</Title>
<XColumn Width="81" Subcolumns="1"><Title>Minutes</Title>
<Subcolumn><d>1</d><d>2</d></Subcolumn></XColumn>
<YColumn Width="243" Subcolumns="3"><Title>Control</Title>
<Subcolumn><d>10</d><d>11</d></Subcolumn>
<Subcolumn><d>12</d><d Excluded="1">999</d></Subcolumn>
<Subcolumn><d>14</d><d>15</d></Subcolumn></YColumn>
</Table>
</GraphPadPrismFile>"""


def _write(tmp_path, text, name="t.pzfx"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_prism_plain_file(tmp_path):
    tables = read_prism(_write(tmp_path, PLAIN))
    assert list(tables) == ["Assay 1"]
    df = tables["Assay 1"]
    assert list(df.columns) == ["Aa", "Bb"]
    assert list(df["Aa"]) == [1.0, 2.0, 3.0]
    assert np.isnan(df["Bb"][1])          # the empty <d> stays a gap


def test_prism_namespaced_file_with_replicates(tmp_path):
    df = read_prism(_write(tmp_path, NAMESPACED))["Decay"]
    assert list(df.columns) == ["Minutes", "Control_1", "Control_2", "Control_3"]
    assert list(df["Minutes"]) == [1.0, 2.0]
    # A point excluded in Prism keeps its row but becomes missing.
    assert np.isnan(df["Control_2"][1])


def test_prism_rejects_other_xml(tmp_path):
    p = _write(tmp_path, "<?xml version='1.0'?><Something/>", "x.pzfx")
    with pytest.raises(ValueError):
        read_prism(p)


def test_old_binary_pzf_explains_itself(tmp_path):
    """The old binary .pzf still cannot be read, and says what to do."""
    p = tmp_path / "old.pzf"
    p.write_bytes(b"\x00\x01binary")
    with pytest.raises(ValueError) as e:
        read_any(str(p))
    assert "PZFX" in str(e.value)


def test_prism_project_round_trip(tmp_path):
    """A .prism file is a zip; build a minimal one and read it back."""
    import json
    import zipfile
    p = tmp_path / "mini.prism"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("document.json", json.dumps({"sheets": {"data": ["S1"]}}))
        z.writestr("data/sheets/S1/sheet.json", json.dumps({
            "title": "My assay",
            "table": {"uid": "T1", "format": "xy", "replicatesCount": 2,
                      "rowTitlesDataSet": "R", "xDataSet": "X",
                      "dataSets": ["Y"]}}))
        z.writestr("data/sets/R.json", json.dumps({"title": "Sample"}))
        z.writestr("data/sets/X.json", json.dumps({"title": "Dose"}))
        z.writestr("data/sets/Y.json", json.dumps({"title": "Response"}))
        z.writestr("data/tables/T1/data.csv", "low,1,10,11\nhigh,2,20,21\n")
    tables = read_any(str(p))
    df = tables["My assay"]
    assert list(df.columns) == ["Sample", "Dose", "Response_1", "Response_2"]
    assert list(df["Response_2"]) == ["11", "21"]


def test_prism_project_rejects_a_plain_zip(tmp_path):
    import zipfile
    p = tmp_path / "not.prism"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("hello.txt", "nothing here")
    with pytest.raises(ValueError):
        read_any(str(p))


def test_json_list_of_records(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps([{"a": 1, "b": 2}, {"a": 3, "b": 4}]))
    df = read_json_table(str(p))
    assert list(df.columns) == ["a", "b"] and len(df) == 2


def test_json_dict_of_columns(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"Control": [1, 2, 3], "Treated": [4, 5, 6]}))
    df = read_json_table(str(p))
    assert list(df["Treated"]) == [4, 5, 6]


def test_json_ragged_columns_are_padded(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"a": [1, 2, 3], "b": [4]}))
    df = read_json_table(str(p))
    assert len(df) == 3 and np.isnan(df["b"][1])


def test_csv_and_semicolon_csv(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("Control,Treated\n1,2\n3,4\n")
    df = read_any(str(p))["data"]
    assert list(df.columns) == ["Control", "Treated"]
    q = tmp_path / "e.csv"
    q.write_text("Control;Treated\n1;2\n3;4\n")
    assert list(read_any(str(q))["data"].columns) == ["Control", "Treated"]


def test_tab_separated(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("A\tB\n1\t2\n")
    assert list(read_any(str(p))["data"].columns) == ["A", "B"]
