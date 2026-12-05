from pathlib import Path

import pytest

import protkit as pk
from protkit.cli import main
from protkit.viewer import COLOR_SCHEMES, residue_colors, ss_records, view_html

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_cli_info_and_compare(capsys, tmp_path):
    main(["info", "2RBG"])
    out = capsys.readouterr().out
    assert "chain A (124 aa)" in out and "1.75" in out
    main(["compare", "2RBG", "2RBG", "--chain-mobile", "A", "--chain-target", "B",
          "-o", str(tmp_path / "fit.pdb")])  # fmt: skip
    out = capsys.readouterr().out
    assert "TM-score" in out and (tmp_path / "fit.pdb").exists()


def test_cli_table_csv(tmp_path):
    main(["table", "1A8O", "-o", str(tmp_path / "t.csv")])
    assert (tmp_path / "t.csv").read_text().startswith("chain,resseq")


def test_viewer_html(dimer):
    html = view_html(dimer, color="chain")
    assert "3Dmol" in html and "createViewer" in html
    assert "</script><script>" not in html.split("const data")[1][:200]
    for scheme in COLOR_SCHEMES:
        colors = residue_colors(dimer, scheme)
        assert len(colors) == 248 and all(c.startswith("#") for c in colors.values())


def test_ss_records_round_trip(capsid):
    rec = ss_records(capsid)
    back = pk.parse_models(rec + "\n" + pk.to_pdb_string(capsid))[0]
    assert len(back.header["helices"]) == rec.count("HELIX")


def test_streamlit_app_runs():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    at.selectbox(key="main_example").set_value("2EQQ").run()
    assert not at.exception, at.exception
    for view in ["3D studio", "Backbone", "Contacts", "Surface", "Compare"]:
        at.button_group(key="view").set_value(view).run()
        assert not at.exception, (view, at.exception)
    at.button_group(key="compare_mode").set_value("Another structure").run()
    assert not at.exception, at.exception
    assert any(m.startswith("<div") for m in [x.value for x in at.markdown])
