import json
import os

ipynb_path = "Transformers_Homework.ipynb"
py_path = "Transformers_Homework.py"

with open(ipynb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

py_lines = []
for cell in nb.get("cells", []):
    cell_type = cell.get("cell_type", "")
    source = cell.get("source", [])
    
    # ensure source is a list of strings
    if isinstance(source, str):
        source = [source]
    
    if cell_type == "code":
        # Sometimes there's no trailing newline in the last line of a block
        code = "".join(source)
        py_lines.append(code)
        if not code.endswith("\n"):
            py_lines.append("\n")
        py_lines.append("\n")
    elif cell_type == "markdown":
        text = "".join(source)
        for line in text.split("\n"):
            py_lines.append(f"# {line}\n")
        py_lines.append("\n")

with open(py_path, "w", encoding="utf-8") as f:
    f.writelines(py_lines)

print("Conversion complete!")
