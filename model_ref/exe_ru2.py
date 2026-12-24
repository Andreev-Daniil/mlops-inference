import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("utf-8", errors="ignore")
runs = re.findall(r"[ -~\u0400-\u04FF\u2013\u2014\u00ab\u00bb\u2116]{25,}", text)
out = []
for r in runs:
    cyr = sum(1 for c in r if "\u0400" <= c <= "\u04FF")
    if cyr >= 8 and " " in r.strip() and not re.search(r"[A-Za-z]{20}", r):
        r = r.strip()
        if r not in out:
            out.append(r)
with open("model_ref/exe_ru2.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("phrases:", len(out))
