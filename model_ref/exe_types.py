import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("latin-1")

out = []
for pat in [r"checker\.[A-Za-z]{3,30}", r"hw2\.[A-Za-z]{3,30}", r"struct \{ [^}]{0,400}json:\"(transport|request|keys|mutate|deployment|before|after|initial|changed|hostEnv|passwordEnv)[^}]{0,400}\}"]:
    seen = set()
    for m in re.finditer(pat, text):
        s = m.group(0)
        if s not in seen:
            seen.add(s)
            out.append(s)
with open("model_ref/exe_types.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("types:", len(out))
