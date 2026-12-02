from maca_b.knowledge.chunking import chunk_blocks, split_sentences
from maca_b.knowledge.schemas import Block, PackConfig

CFG = PackConfig(name="t", title="t", source_files=["x.md"], chunk_target_words=12, chunk_overlap_sentences=1)


def test_split_sentences():
    assert split_sentences("One two. Three four! Five six?") == ["One two.", "Three four!", "Five six?"]


def test_chunks_do_not_cross_sections():
    blocks = [
        Block(page=1, text="Alpha", is_heading=True),
        Block(page=1, text="Aaa bbb ccc. Ddd eee fff."),
        Block(page=2, text="Beta", is_heading=True),
        Block(page=2, text="Ggg hhh iii. Jjj kkk lll."),
    ]
    chunks = chunk_blocks(blocks, CFG, "x.md")
    assert [c.section for c in chunks] == ["Alpha", "Beta"]
    assert all(c.text.strip() for c in chunks)


def test_overlap_and_no_overlap_only_chunk():
    s = " ".join(f"Sentence number {i} has five words." for i in range(6))
    chunks = chunk_blocks([Block(page=1, text=s)], CFG, "x.md")
    assert len(chunks) >= 2
    first_last = chunks[0].text.split(". ")[-1].strip()
    assert first_last.rstrip(".") in chunks[1].text  # kalimat terakhir chunk 1 muncul lagi di chunk 2
    assert len({c.chunk_id for c in chunks}) == len(chunks)