import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("latin-1")

keywords = [
    'yaml:"', 'json:"', "hw2-check", "dz2", "result.txt", "model_name",
    "request_example", "example_request", "predict_path", "metadata_path",
    "inference.", "MODEL_NAME", "MODEL_PATH", "port-forward", "portforward",
    "readiness", "liveness", "/ready", "/health", "/v2", "rollback",
    "set image", "set env", "rollout", "scale", "load", "psql", "postgres",
    "UPDATE", "SELECT", "entity", "features", "secret", "SKIP", "PASS", "FAIL",
    "usage", "Usage", "flag", "--", "kubeconfig", "context", "admin",
]
out = []
seen = set()
for kw in keywords:
    for m in re.finditer(re.escape(kw), text):
        s = max(0, m.start() - 80)
        e = min(len(text), m.end() + 200)
        ctx = text[s:e]
        ctx = "".join(c if 32 <= ord(c) < 127 else "|" for c in ctx)
        if ctx in seen:
            continue
        seen.add(ctx)
        out.append(f"[{kw}] ...{ctx}...")

with open("model_ref/exe_context2.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("contexts:", len(out))
