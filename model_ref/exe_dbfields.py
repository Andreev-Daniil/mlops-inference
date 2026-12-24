import re

data = open("hw2-windows-amd64.exe", "rb").read()
ru = data.decode("utf-8", errors="ignore")

for kw in ["db.before", "db.after", "db.keys", "db.deployment", "db.mutate", "db.port",
           "db.passwordEnv", "db.inputs", "db.output", "задайте before", "и after должны",
           "UPDATE_IMAGE", "update.json", "before.json", "images.json"]:
    idxs = [m.start() for m in re.finditer(re.escape(kw), ru)]
    print(f"{kw}: {len(idxs)} hits")
    for i in idxs[:2]:
        s = max(0, i - 250)
        e = min(len(ru), i + 350)
        ctx = "".join(c if (c.isprintable() or c == "\n") else "|" for c in ru[s:e])
        print("   ", ctx)
