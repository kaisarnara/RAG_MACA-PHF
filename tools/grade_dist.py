import openpyxl, collections
ws = openpyxl.load_workbook(r"data\pools\pool_A_labeled.xlsx").active
c = collections.defaultdict(collections.Counter)
for r in ws.iter_rows(min_row=2, values_only=True):
    if r[6] is not None:
        c[r[0]][int(r[6])] += 1
for q in sorted(c):
    print(q, "grade2=%d grade1=%d grade0=%d" % (c[q][2], c[q][1], c[q][0]))
