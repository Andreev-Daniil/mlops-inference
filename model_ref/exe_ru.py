import re

data = open("hw2-windows-amd64.exe", "rb").read()
text = data.decode("utf-8", errors="ignore")
runs = re.findall(r"[\u0400-\u04FF][\u0400-\u04FF\x20-\x7e.,:;/%()\-—«»№\u0400-\u04FF]{8,}", text)
seen = []
for r in runs:
    if r not in seen:
        seen.append(r)
with open("model_ref/exe_ru.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(seen))
print("russian strings:", len(seen))
