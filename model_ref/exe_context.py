import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("latin-1")

keywords = [
    "check.yaml", "request_example", "transport", "extras", "model_name",
    "MODEL_NAME", "MODEL_PATH", "/metadata", "/predict", "port-forward",
    "readinessProbe", "livenessProbe", "rollback", "rollout", "feature",
    "inference-db", "model-download", "inference-data", "inference-config",
    "kubectl", "apply -", "namespace", "SKIP", "points", "max_replicas",
    "min_replicas", "cpu", "Secret", "ConfigMap", "image", "grpc", "http",
    "example", "schema", "yaml:", "json:", "failed", "error", "timeout",
]
out = []
for kw in keywords:
    for m in re.finditer(re.escape(kw), text):
        s = max(0, m.start() - 100)
        e = min(len(text), m.end() + 150)
        ctx = text[s:e]
        ctx = "".join(c if 32 <= ord(c) < 127 else "|" for c in ctx)
        out.append(f"[{kw}] ...{ctx}...")

with open("model_ref/exe_context.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("contexts:", len(out))
