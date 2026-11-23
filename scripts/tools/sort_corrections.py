"""Ordena data/prompts/corrections.json por número de caso (SIJ_1 ... SIJ_9) sin cambiar su contenido."""
import json
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "data" / "prompts" / "corrections.json"
d = json.loads(p.read_text(encoding="utf-8"))
keys = sorted((k for k in d if k.startswith("SIJ_")), key=lambda c: int(c.split("_")[1]))
lines = ["{", f' "_info": {json.dumps(d["_info"], ensure_ascii=False)},']
for i, k in enumerate(keys):
    notes, ops = json.dumps(d[k]["notes"], ensure_ascii=False), d[k]["ops"]
    if not ops:
        s = f' "{k}": {{"notes": {notes}, "ops": []}}'
    else:
        body = ",\n".join("   " + json.dumps(o, ensure_ascii=False) for o in ops)
        s = f' "{k}": {{\n  "notes": {notes},\n  "ops": [\n{body}\n  ]\n }}'
    lines.append(s + ("," if i < len(keys) - 1 else ""))
lines.append("}")
p.write_text("\n".join(lines) + "\n", encoding="utf-8")
assert json.loads(p.read_text(encoding="utf-8")) == d, "el contenido cambió"
print("ordenado:", keys)
