import yaml, pathlib
p = pathlib.Path(r"knowledge_packs\storytelling_with_data\graph.yaml")
d = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
print(len(d["concepts"]), "konsep;", len(d["examples"]), "contoh;",
      len(d["relations"]["prerequisite"]), "prasyarat;", len(d["relations"]["related"]), "terkait")
