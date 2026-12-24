import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("latin-1")

names = set(re.findall(r"[a-z_]{2,20}\.(?:json|yaml|yml)", text))
print("file names:", sorted(names))

for kw in ["before", "after"]:
    for m in re.finditer(r'json:"' + kw + r'"', text):
        s = max(0, m.start() - 300)
        e = min(len(text), m.end() + 300)
        ctx = "".join(c if 32 <= ord(c) < 127 else "|" for c in text[s:e])
        print(f"\n===[{kw}]===\n{ctx}")
