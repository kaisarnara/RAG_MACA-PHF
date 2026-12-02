import openpyxl
wb = openpyxl.load_workbook(r"data\pools\pool_A_labeled.xlsx")
print("sheet:", wb.sheetnames)
ws = wb.active
print("header:", [c.value for c in ws[1]])
n = 0
for row in ws.iter_rows(min_row=2):
    if row[0].value == "Q002":
        n += 1
        if n <= 6:
            print(row[2].value, "| G =", repr(row[6].value), "| H =", repr(row[7].value if len(row) > 7 else None))
print("baris Q002:", n)
