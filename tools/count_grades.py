import collections, os, time
from openpyxl import load_workbook
p = "data/pools/pool_A_labeled.xlsx"
print("terakhir diubah:", time.ctime(os.path.getmtime(p)))
ws = load_workbook(p, read_only=True, data_only=True).active
c = collections.defaultdict(lambda: [0, 0])
for i, row in enumerate(ws.iter_rows(values_only=True)):
    if i == 0 or not row[0]:
        continue
    c[row[0]][1] += 1
    if row[6] is not None and str(row[6]).strip() != "":
        c[row[0]][0] += 1
for q in sorted(c)[:6]:
    print(q, f"{c[q][0]}/{c[q][1]} terisi")
