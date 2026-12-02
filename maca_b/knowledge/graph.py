"""Graf konsep untuk Graph RAG: spesifikasi (graph.yaml), pembangun, dan antarmuka GraphStore.

Graf dikurasi tangan dari struktur buku: simpul Bab, Konsep, Contoh, dan Chunk. Rentang chunk memakai
NOMOR chunk (angka di belakang chunk_id). 'anchor' = potongan judul seksi pada chunk awal rentang; bila tidak
cocok, indeks kemungkinan berubah dan pembangunan graf dihentikan.

Jenis sisi: CONTAINS (bab->chunk), COVERS (konsep/contoh->chunk), PREREQUISITE_OF (konsep->konsep),
RELATED_TO (konsep<->konsep), ILLUSTRATES (contoh->konsep).
Hanya id, seksi, dan halaman chunk yang disimpan di graf; teks buku tidak.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, deque
from pathlib import Path
from typing import Optional, Protocol, Sequence

import networkx as nx
import yaml
from pydantic import BaseModel, Field, model_validator

from .schemas import Chunk

CONTAINS, COVERS, PREREQ, RELATED, ILLUSTRATES = "CONTAINS", "COVERS", "PREREQUISITE_OF", "RELATED_TO", "ILLUSTRATES"
PREFIX = {"chapter": "H:", "concept": "C:", "example": "E:"}


class GraphBuildError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__(f"{len(problems)} masalah saat membangun graf")
        self.problems = problems


# ---------------------------- spesifikasi ----------------------------
class NodeSpec(BaseModel):
    ranges: list[tuple[int, int]] = Field(min_length=1)
    anchor: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        for a, b in self.ranges:
            if a > b:
                raise ValueError(f"rentang terbalik: [{a}, {b}]")
        if self.anchor and len(self.anchor) != len(self.ranges):
            raise ValueError("jumlah anchor harus sama dengan jumlah rentang (atau dikosongkan)")
        return self


class ConceptSpec(NodeSpec):
    pass


class ExampleSpec(NodeSpec):
    illustrates: list[str] = Field(default_factory=list)


class Relations(BaseModel):
    prerequisite: list[tuple[str, str]] = Field(default_factory=list)
    related: list[tuple[str, str]] = Field(default_factory=list)


class GraphSpec(BaseModel):
    version: int
    pack: str
    chapters: dict[str, tuple[int, int]]
    concepts: dict[str, ConceptSpec]
    examples: dict[str, ExampleSpec] = Field(default_factory=dict)
    relations: Relations = Field(default_factory=Relations)

    @model_validator(mode="after")
    def _check(self):
        ids = list(self.chapters) + list(self.concepts) + list(self.examples)
        dup = sorted(i for i, n in Counter(ids).items() if n > 1)
        if dup:
            raise ValueError(f"id ganda (bab/konsep/contoh harus unik): {dup}")
        for k, (a, b) in self.chapters.items():
            if a > b:
                raise ValueError(f"bab {k}: rentang terbalik [{a}, {b}]")
        ch = sorted(self.chapters.items(), key=lambda kv: kv[1][0])
        for (k1, r1), (k2, r2) in zip(ch, ch[1:]):
            if r1[1] >= r2[0]:
                raise ValueError(f"bab {k1} dan {k2} tumpang tindih: {r1} vs {r2}")
        for e, es in self.examples.items():
            for c in es.illustrates:
                if c not in self.concepts:
                    raise ValueError(f"contoh {e} merujuk konsep yang tidak ada: {c}")
        seen: set[frozenset] = set()
        for kind, pairs in (("prerequisite", self.relations.prerequisite), ("related", self.relations.related)):
            for a, b in pairs:
                for x in (a, b):
                    if x not in self.concepts:
                        raise ValueError(f"relasi {kind} memakai konsep yang tidak ada: {x}")
                if a == b:
                    raise ValueError(f"relasi {kind} ke diri sendiri: {a}")
        for a, b in self.relations.related:
            key = frozenset((a, b))
            if key in seen:
                raise ValueError(f"relasi related ganda: {a} - {b}")
            seen.add(key)
        if len(set(map(tuple, self.relations.prerequisite))) != len(self.relations.prerequisite):
            raise ValueError("relasi prerequisite ganda")
        dg = nx.DiGraph(list(map(tuple, self.relations.prerequisite)))
        if not nx.is_directed_acyclic_graph(dg):
            cyc = nx.find_cycle(dg)
            raise ValueError("relasi prerequisite membentuk siklus: " + " -> ".join(u for u, _ in cyc) + f" -> {cyc[0][0]}")
        return self


def load_spec(path: Path) -> GraphSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    return GraphSpec.model_validate(raw)


# ---------------------------- pembangun ----------------------------
def chunk_no(chunk_id: str) -> int:
    return int(chunk_id.rsplit("-", 1)[-1])


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = re.sub("[\u2010-\u2015\u2212]", "-", s).replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", s).casefold().strip()


def compress(nums: Sequence[int]) -> str:
    out, nums = [], sorted(nums)
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}" if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ", ".join(out)


def build_graph(spec: GraphSpec, chunks: Sequence[Chunk]) -> tuple[nx.MultiDiGraph, dict]:
    problems: list[str] = []
    by_no = {chunk_no(c.chunk_id): c for c in chunks}
    g = nx.MultiDiGraph()
    for c in chunks:
        g.add_node(c.chunk_id, kind="chunk", no=chunk_no(c.chunk_id), section=c.section, p0=c.page_start, p1=c.page_end)

    def members(label: str, ranges, anchors) -> list[str]:
        ids: list[str] = []
        for i, (a, b) in enumerate(ranges):
            got = [by_no[n] for n in range(a, b + 1) if n in by_no]
            if not got:
                problems.append(f"{label}: tidak ada chunk pada rentang [{a}, {b}]")
                continue
            if anchors:
                head = by_no.get(a)
                if head is None:
                    problems.append(f"{label}: chunk awal {a} tidak ada (anchor {anchors[i]!r} tidak bisa dicek)")
                elif norm(anchors[i]) not in norm(head.section or ""):
                    problems.append(f"{label}: anchor {anchors[i]!r} tidak ada di judul seksi chunk {a} ({head.section!r})")
            ids += [c.chunk_id for c in got if c.chunk_id not in ids]
        return ids

    chapter_of: dict[str, str] = {}
    for name, (a, b) in spec.chapters.items():
        ids = members(f"bab {name}", [(a, b)], [])
        g.add_node(PREFIX["chapter"] + name, kind="chapter", label=name, n_chunks=len(ids))
        for cid in ids:
            g.add_edge(PREFIX["chapter"] + name, cid, key=CONTAINS, rel=CONTAINS)
            chapter_of[cid] = name

    cover: dict[str, dict[str, list[str]]] = {"concept": {}, "example": {}}
    for kind, items in (("concept", spec.concepts), ("example", spec.examples)):
        for name, s in items.items():
            ids = members(f"{kind} {name}", s.ranges, s.anchor)
            cover[kind][name] = ids
            node = PREFIX[kind] + name
            g.add_node(node, kind=kind, label=name, n_chunks=len(ids))
            for cid in ids:
                g.add_edge(node, cid, key=COVERS, rel=COVERS)

    if problems:
        raise GraphBuildError(problems)

    for a, b in spec.relations.prerequisite:
        g.add_edge("C:" + a, "C:" + b, key=PREREQ, rel=PREREQ)
    for a, b in spec.relations.related:
        g.add_edge("C:" + a, "C:" + b, key=RELATED, rel=RELATED)
        g.add_edge("C:" + b, "C:" + a, key=RELATED, rel=RELATED)
    for e, s in spec.examples.items():
        for c in s.illustrates:
            g.add_edge("E:" + e, "C:" + c, key=ILLUSTRATES, rel=ILLUSTRATES)

    report = _report(spec, chunks, g, chapter_of, cover)
    return g, report


def _report(spec, chunks, g, chapter_of, cover) -> dict:
    nos = {c.chunk_id: chunk_no(c.chunk_id) for c in chunks}
    covered_c = Counter(cid for ids in cover["concept"].values() for cid in ids)
    covered_any = set(covered_c) | {cid for ids in cover["example"].values() for cid in ids}
    per_chapter = {}
    for ch in spec.chapters:
        ids = [cid for cid, c in chapter_of.items() if c == ch]
        unc = [nos[cid] for cid in ids if cid not in covered_any]
        per_chapter[ch] = {"n": len(ids), "tak_tercakup": len(unc), "rentang_tak_tercakup": compress(unc)}
    rel_nodes = {"C:" + x for pair in spec.relations.prerequisite + spec.relations.related for x in pair}
    isolated = sorted(c for c in spec.concepts if "C:" + c not in rel_nodes)
    und = nx.Graph()
    und.add_nodes_from("C:" + c for c in spec.concepts)
    und.add_edges_from(("C:" + a, "C:" + b) for a, b in spec.relations.prerequisite + spec.relations.related)
    return {
        "n_chunks": len(chunks),
        "n_tanpa_bab": sum(1 for c in chunks if c.chunk_id not in chapter_of),
        "n_chunk_tercakup_konsep": len(covered_c),
        "n_chunk_tercakup_konsep_atau_contoh": len(covered_any),
        "n_chunk_di_banyak_konsep": sum(1 for n in covered_c.values() if n > 1),
        "ukuran_konsep": {k: len(v) for k, v in cover["concept"].items()},
        "per_bab": per_chapter,
        "konsep_terisolasi": isolated,
        "komponen_terhubung_konsep": nx.number_connected_components(und),
        "sisi": dict(Counter(k for _, _, k in g.edges(keys=True))),
    }


# ---------------------------- antarmuka akses ----------------------------
class GraphStore(Protocol):
    def concepts(self) -> list[str]: ...
    def examples(self) -> list[str]: ...
    def chunks_of(self, name: str) -> list[str]: ...
    def concepts_of_chunk(self, chunk_id: str) -> list[str]: ...
    def chapter_of_chunk(self, chunk_id: str) -> Optional[str]: ...
    def examples_of(self, concept: str) -> list[str]: ...
    def prerequisites(self, concept: str, depth: int = 1) -> list[str]: ...
    def dependents(self, concept: str, depth: int = 1) -> list[str]: ...
    def related(self, concept: str) -> list[str]: ...


class NetworkxGraphStore:
    def __init__(self, g: nx.MultiDiGraph):
        self.g = g

    def _node(self, name: str) -> str:
        for p in PREFIX.values():
            if p + name in self.g:
                return p + name
        raise KeyError(f"simpul tidak dikenal: {name}")

    def _names(self, kind: str) -> list[str]:
        return sorted(n[2:] for n, d in self.g.nodes(data=True) if d.get("kind") == kind)

    def concepts(self) -> list[str]:
        return self._names("concept")

    def examples(self) -> list[str]:
        return self._names("example")

    def chunks_of(self, name: str) -> list[str]:
        node = self._node(name)
        rel = CONTAINS if node.startswith("H:") else COVERS
        ids = [v for _, v, k in self.g.out_edges(node, keys=True) if k == rel]
        return sorted(ids, key=lambda c: self.g.nodes[c]["no"])

    def concepts_of_chunk(self, chunk_id: str) -> list[str]:
        return sorted(u[2:] for u, _, k in self.g.in_edges(chunk_id, keys=True) if k == COVERS and u.startswith("C:"))

    def chapter_of_chunk(self, chunk_id: str) -> Optional[str]:
        for u, _, k in self.g.in_edges(chunk_id, keys=True):
            if k == CONTAINS:
                return u[2:]
        return None

    def examples_of(self, concept: str) -> list[str]:
        return sorted(u[2:] for u, _, k in self.g.in_edges("C:" + concept, keys=True) if k == ILLUSTRATES)

    def _walk(self, concept: str, rel: str, forward: bool, depth: int) -> list[str]:
        start, seen, out = "C:" + concept, {"C:" + concept}, []
        q = deque([(start, 0)])
        while q:
            n, d = q.popleft()
            if d == depth:
                continue
            edges = self.g.out_edges(n, keys=True) if forward else self.g.in_edges(n, keys=True)
            nxt = sorted((v if forward else u) for u, v, k in edges if k == rel)
            for m in nxt:
                if m not in seen:
                    seen.add(m)
                    out.append(m[2:])
                    q.append((m, d + 1))
        return out

    def prerequisites(self, concept: str, depth: int = 1) -> list[str]:
        return self._walk(concept, PREREQ, False, depth)

    def dependents(self, concept: str, depth: int = 1) -> list[str]:
        return self._walk(concept, PREREQ, True, depth)

    def related(self, concept: str) -> list[str]:
        return sorted(v[2:] for _, v, k in self.g.out_edges("C:" + concept, keys=True) if k == RELATED)


def to_json(g: nx.MultiDiGraph, meta: dict) -> dict:
    return {"meta": meta,
            "nodes": [{"id": n, **d} for n, d in g.nodes(data=True)],
            "edges": [{"u": u, "v": v, "rel": k} for u, v, k in g.edges(keys=True)]}


def from_json(obj: dict) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for n in obj["nodes"]:
        n = dict(n)
        g.add_node(n.pop("id"), **n)
    for e in obj["edges"]:
        g.add_edge(e["u"], e["v"], key=e["rel"], rel=e["rel"])
    return g