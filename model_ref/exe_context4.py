import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("utf-8", errors="ignore")

keywords = [
    "check.yaml", "UPDATE_IMAGE", "request.json", "before", "after",
    "Redis SET", "redis", "hw2-check", "model_name", "transport",
    "extras", "example", "inputs", "signature", "сигнатур", "metadata",
    "пробы", "реплики", "HPA", "Secret", "PVC", "Job", "ConfigMap",
    "откат", "обновлен", "образ", "балл", "SKIP", "skip", "INFRA",
    "grpc", "http", "port", "путь", "пример", "запрос", "база", "признак",
]
out = []
seen = set()
for kw in keywords:
    for m in re.finditer(re.escape(kw), text):
        s = max(0, m.start() - 150)
        e = min(len(text), m.end() + 350)
        ctx = text[s:e]
        ctx = "".join(c if (c.isprintable() or c == "\n") else "|" for c in ctx)
        if ctx in seen:
            continue
        seen.add(ctx)
        out.append(f"===[{kw}]===\n{ctx}\n")

with open("model_ref/exe_context4.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("contexts:", len(out))
