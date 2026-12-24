import re
import sys

data = open("hw2-windows-amd64.exe", "rb").read()
strings = re.findall(rb"[\x20-\x7e]{6,}", data)
out = [s.decode() for s in strings]
with open("model_ref/exe_strings.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("total strings:", len(out))

keywords = ["check.yaml", "transport", "request_example", "port-forward", "metadata",
            "readiness", "liveness", "kubectl", "namespace", "MODEL_NAME", "MODEL_PATH",
            "configmap", "inference", "predict", "grpc", "http", "extras", "rollback",
            "feature", "secret", "pvc", "job", "hpa", "scale", "curl", "/v2", "health"]
seen = set()
for s in out:
    low = s.lower()
    if any(k.lower() in low for k in keywords) and len(s) < 200:
        if s not in seen:
            seen.add(s)
print("matched:", len(seen))
