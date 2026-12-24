import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("utf-8", errors="ignore")

keywords = ["check.yaml", "hostEnv", "mutate", "db,omitempty", "initial", "changed",
            "model_name", "request.json", "UPDATE_IMAGE", "Redis SET", "База признаков",
            "keys", "container", "transport"]
out = []
seen = set()
for kw in keywords:
    for m in re.finditer(re.escape(kw), text):
        s = max(0, m.start() - 400)
        e = min(len(text), m.end() + 600)
        ctx = text[s:e]
        ctx = "".join(c if (c.isprintable() or c == "\n") else "|" for c in ctx)
        key = ctx[300:500]
        if key in seen:
            continue
        seen.add(key)
        out.append(f"===[{kw}]===\n{ctx}\n")

with open("model_ref/exe_schema.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("contexts:", len(out))
