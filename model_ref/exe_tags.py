import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("latin-1")

pats = [
    r'json:"[a-z_]{3,30}"',
    r'yaml:"[a-z_]{3,30}"',
]
tags = {}
for p in pats:
    for m in re.finditer(p, text):
        tag = m.group(0)
        if tag not in tags:
            s = max(0, m.start() - 120)
            e = min(len(text), m.end() + 120)
            ctx = "".join(c if 32 <= ord(c) < 127 else "|" for c in text[s:e])
            tags[tag] = ctx

interesting = ["transport", "model", "before", "after", "example", "port", "path",
               "extras", "request", "image", "grpc", "http", "feature", "redis",
               "secret", "config", "name", "predict", "infer", "input", "output"]
with open("model_ref/exe_tags.txt", "w", encoding="utf-8") as f:
    for tag, ctx in tags.items():
        if any(k in tag.lower() for k in interesting):
            f.write(f"{tag}\n    {ctx}\n\n")
print("tags total:", len(tags))
