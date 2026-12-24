import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("latin-1")

keywords = [
    "UPDATE_IMAGE", "request.json", "before", "after", "example", "grpc",
    "model_name", "transport", "extras", "feature", "redis", "Redis",
    "inference-config", "inference-db", "model-download", "inference-data",
    "check.yaml", "dz2", "result.json", "hw2-check", "SKIP", "skip",
    "readiness", "liveness", "signature", "inputs", "outputs", "predict",
    "metadata", "rollback", "image", "port", "path", "hpa", "database",
    "config", "probes", "pvc", "service", "deployment", "update",
]
out = []
seen = set()
for kw in keywords:
    for m in re.finditer(re.escape(kw), text):
        s = max(0, m.start() - 60)
        e = min(len(text), m.end() + 250)
        ctx = text[s:e]
        ctx = "".join(c if 32 <= ord(c) < 127 else "|" for c in ctx)
        if ctx in seen:
            continue
        seen.add(ctx)
        out.append(f"[{kw}] ...{ctx}...")

with open("model_ref/exe_context3.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("contexts:", len(out))
