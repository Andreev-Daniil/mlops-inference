import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("latin-1")

tags = {}
for m in re.finditer(r'json:"[a-zA-Z_,]{2,40}"', text):
    tag = m.group(0)
    if tag not in tags:
        s = max(0, m.start() - 200)
        e = min(len(text), m.end() + 200)
        ctx = "".join(c if 32 <= ord(c) < 127 else "|" for c in text[s:e])
        tags[tag] = ctx

with open("model_ref/exe_tags_all.txt", "w", encoding="utf-8") as f:
    for tag, ctx in tags.items():
        f.write(f"{tag}\n    {ctx}\n\n")

ru = data.decode("utf-8", errors="ignore")
out = []
for kw in ["redis", "Redis", "6379", "AUTH", "hw2-check-redis", "db.json", "password", "пароль"]:
    for m in re.finditer(re.escape(kw), ru):
        s = max(0, m.start() - 200)
        e = min(len(ru), m.end() + 300)
        ctx = "".join(c if (c.isprintable() or c == "\n") else "|" for c in ru[s:e])
        out.append(f"===[{kw}]===\n{ctx}\n")
with open("model_ref/exe_redis.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("tags:", len(tags), "redis contexts:", len(out))
