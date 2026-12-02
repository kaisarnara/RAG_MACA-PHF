import copy
import json
from pathlib import Path

import pytest

from maca_b.knowledge.graph import (GraphBuildError, GraphSpec, NetworkxGraphStore, build_graph, chunk_no, compress,
                                    from_json, load_spec, norm, to_json)
from maca_b.knowledge.schemas import Chunk


def mk(no, section="S", p=1):
    return Chunk(chunk_id=f"pack-pack-{no:05d}", pack="pack", source_file="f", section=section,
                 page_start=p, page_end=p, text="x", n_words=1)


CHUNKS = [mk(n, "Intro" if n < 20 else ("Alpha topic" if n < 30 else "Beta topic")) for n in range(10, 41)]

BASE = {
    "version": 0, "pack": "pack",
    "chapters": {"CH_A": [10, 24], "CH_B": [25, 40]},
    "concepts": {
        "A": {"ranges": [[20, 24]], "anchor": ["alpha"]},
        "B": {"ranges": [[30, 35]], "anchor": ["Beta"]},
        "C": {"ranges": [[26, 29], [36, 38]]},
        "D": {"ranges": [[11, 12]]},
    },
    "examples": {"EX": {"ranges": [[39, 40]], "illustrates": ["B"]}},
    "relations": {"prerequisite": [["A", "B"], ["B", "C"]], "related": [["A", "C"]]},
}


def spec(**over):
    d = copy.deepcopy(BASE)
    d.update(over)
    return GraphSpec.model_validate(d)


def test_helpers():
    assert chunk_no("storytelling_with_data-storytelling_with_data-00119") == 119
    assert compress([1, 2, 3, 7, 9, 10]) == "1-3, 7, 9-10"
    assert norm("Non\u2011strategic  It\u2019s") == "non-strategic it's"


def test_build_and_store():
    g, rep = build_graph(spec(), CHUNKS)
    st = NetworkxGraphStore(g)
    assert st.concepts() == ["A", "B", "C", "D"] and st.examples() == ["EX"]
    assert [c[-5:] for c in st.chunks_of("C")] == ["00026", "00027", "00028", "00029", "00036", "00037", "00038"]
    assert st.concepts_of_chunk("pack-pack-00031") == ["B"]
    assert st.chapter_of_chunk("pack-pack-00031") == "CH_B" and st.chapter_of_chunk("pack-pack-00021") == "CH_A"
    assert st.examples_of("B") == ["EX"]
    assert st.prerequisites("C", 1) == ["B"] and st.prerequisites("C", 2) == ["B", "A"]
    assert st.dependents("A", 1) == ["B"] and st.dependents("A", 2) == ["B", "C"]
    assert st.related("A") == ["C"] and st.related("C") == ["A"]
    assert len(st.chunks_of("CH_A")) == 15
    with pytest.raises(KeyError):
        st.chunks_of("NOPE")
    assert rep["n_chunks"] == 31 and rep["sisi"]["PREREQUISITE_OF"] == 2 and rep["sisi"]["RELATED_TO"] == 2
    assert rep["konsep_terisolasi"] == ["D"]
    assert rep["n_chunk_tercakup_konsep"] == 5 + 6 + 7 + 2


def test_json_roundtrip():
    g, _ = build_graph(spec(), CHUNKS)
    g2 = from_json(json.loads(json.dumps(to_json(g, {"x": 1}))))
    s1, s2 = NetworkxGraphStore(g), NetworkxGraphStore(g2)
    assert s1.chunks_of("C") == s2.chunks_of("C") and s1.prerequisites("C", 2) == s2.prerequisites("C", 2)
    assert g.number_of_edges() == g2.number_of_edges()


def test_graph_has_no_book_text():
    g, _ = build_graph(spec(), CHUNKS)
    for _, d in g.nodes(data=True):
        assert "text" not in d


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d["concepts"]["A"].update(ranges=[[24, 20]]), "terbalik"),
    (lambda d: d["concepts"]["A"].update(anchor=["x", "y"]), "anchor"),
    (lambda d: d["relations"]["prerequisite"].append(["B", "A"]), "siklus"),
    (lambda d: d["relations"]["prerequisite"].append(["A", "ZZ"]), "tidak ada"),
    (lambda d: d["relations"]["related"].append(["C", "A"]), "ganda"),
    (lambda d: d["relations"]["related"].append(["A", "A"]), "diri sendiri"),
    (lambda d: d["examples"]["EX"].update(illustrates=["ZZ"]), "tidak ada"),
    (lambda d: d["concepts"].update(CH_A={"ranges": [[1, 2]]}), "ganda"),
    (lambda d: d["chapters"].update(CH_B=[20, 40]), "tumpang tindih"),
])
def test_spec_validation_errors(mutate, msg):
    d = copy.deepcopy(BASE)
    mutate(d)
    with pytest.raises(ValueError, match=msg):
        GraphSpec.model_validate(d)


def test_anchor_mismatch_and_empty_range_reported_together():
    d = copy.deepcopy(BASE)
    d["concepts"]["A"]["anchor"] = ["gamma"]
    d["concepts"]["D"]["ranges"] = [[100, 110]]
    with pytest.raises(GraphBuildError) as e:
        build_graph(GraphSpec.model_validate(d), CHUNKS)
    txt = "\n".join(e.value.problems)
    assert "anchor 'gamma'" in txt and "tidak ada chunk pada rentang [100, 110]" in txt and len(e.value.problems) == 2


def test_missing_start_chunk_is_reported():
    ch = [c for c in CHUNKS if chunk_no(c.chunk_id) != 20]
    with pytest.raises(GraphBuildError) as e:
        build_graph(spec(), ch)
    assert any("chunk awal 20 tidak ada" in p for p in e.value.problems)


# ---- pemeriksaan graph.yaml asli (dilewati bila belum ada) ----
REAL = Path("knowledge_packs/storytelling_with_data/graph.yaml")


@pytest.mark.skipif(not REAL.exists(), reason="graph.yaml belum dibuat")
def test_real_spec_is_valid():
    s = load_spec(REAL)
    assert s.pack == "storytelling_with_data"
    assert len(s.concepts) >= 1