import csv, os, sys
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation

src, dst = sys.argv[1], sys.argv[2]
if os.path.exists(dst):
    sys.exit(f"{dst} sudah ada; tidak ditimpa supaya label Anda aman. Hapus manual bila memang ingin mengulang.")

rows = list(csv.DictReader(open(src, encoding="utf-8-sig", newline="")))
cols = ["query_id", "query", "chunk_id", "section", "pages", "text", "grade"]

wb = Workbook()
ws = wb.active
ws.title = "pool"
ws.append(cols)
n_grade = 0
for r in rows:
    g = (r.get("grade") or "").strip()
    gv = int(g) if g in {"0", "1", "2"} else None
    n_grade += gv is not None
    ws.append([r["query_id"], r["query"], r["chunk_id"], r["section"], r["pages"], r["text"], gv])

ws.freeze_panes = "A2"
for col, w in zip("ABCDEFG", [9, 40, 18, 28, 9, 90, 7]):
    ws.column_dimensions[col].width = w
dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True,
                    errorTitle="Grade", error="Isi hanya 0, 1, atau 2")
ws.add_data_validation(dv)
dv.add(f"G2:G{ws.max_row}")
wb.save(dst)
print(f"{len(rows)} baris ditulis ke {dst}; grade terisi: {n_grade}")
