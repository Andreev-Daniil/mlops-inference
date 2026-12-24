import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("latin-1")

anchors = ['json:"container"', 'json:"deployment"', 'json:"mutate"', 'json:"keys"',
           'json:"request"', 'json:"passwordEnv"', 'json:"after"', 'json:"initial"',
           'json:"hostEnv"', 'json:"output"', 'json:"inputs"', 'json:"before"']
for a in anchors:
    m = re.search(re.escape(a), text)
    if not m:
        continue
    s = max(0, m.start() - 600)
    e = min(len(text), m.end() + 600)
    ctx = "".join(c if 32 <= ord(c) < 127 else "|" for c in text[s:e])
    print(f"===[{a}]===\n{ctx}\n")
