# RAG_MACA-PHF

Sistem RAG untuk penemuan lokasi jawaban pada pembelajaran visualisasi data
(komponen B, MACA-PHF: Knowledge Adaptation & Pedagogical Intelligence).

## Prasyarat
- Python 3.13
- Ollama (https://ollama.com)
- PDF buku *Storytelling with Data* (Knaflic) milik sendiri. PDF TIDAK ada di repositori ini karena berhak cipta.

## Instalasi
```powershell
git clone https://github.com/kaisarnara/RAG_MACA-PHF.git
cd RAG_MACA-PHF
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct
```

## Menyiapkan data
1. Letakkan PDF di `knowledge_packs/storytelling_with_data/source/` dengan nama persis `storytelling_with_data.pdf`.
2. Bangun indeks (beberapa menit pada pemakaian pertama karena model embedding diunduh):
   ```powershell
   python -m maca_b.knowledge.index --pack storytelling_with_data
   ```
3. Bangun graf dari `knowledge_packs/storytelling_with_data/graph.yaml`:
   ```powershell
   python -m maca_b.knowledge.graph_build
   ```

Catatan: pengaturan paket (`pack.json`) memakai `page_offset: 16` dan halaman isi 1 sampai 256.
Pakai PDF dengan halaman depan yang sama dengan milik penulis agar nomor halaman pada sitasi cocok.

## Menjalankan
```powershell
python -m pytest -q
python -m maca_b.feedback.demo --llm ollama --model qwen2.5:7b-instruct --retriever graph
```
Untuk komputer dengan RAM kecil, pakai model yang lebih ringan:
```powershell
ollama pull qwen2.5:3b-instruct
python -m maca_b.feedback.demo --llm ollama --model qwen2.5:3b-instruct --retriever graph
```