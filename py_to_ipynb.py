"""
Converts a .py file to a Jupyter notebook (.ipynb).

Usage:
    python py_to_ipynb.py                          # Transformers_Homework.py -> Transformers_Homework.ipynb
    python py_to_ipynb.py my_script.py             # custom input
    python py_to_ipynb.py my_script.py out.ipynb   # custom input + output
"""

import sys
import json
import re
import os

# ── defaults ────────────────────────────────────────────────────────────────
DEFAULT_INPUT  = "Transformers_Homework.py"
DEFAULT_OUTPUT = "Transformers_Homework_converted.ipynb"

input_path  = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
output_path = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(input_path)[0] + "_converted.ipynb"

# ── read source ──────────────────────────────────────────────────────────────
with open(input_path, "r", encoding="utf-8") as f:
    raw = f.read()

# ── split into logical blocks ────────────────────────────────────────────────
# A block boundary is:
#   - A triple-quoted module docstring at the top
#   - A section comment line that starts with repeated dashes (# ---)
#   - A "# %%" or "# In[" cell marker (standard VS Code / Spyder convention)
#   - Any top-level comment that acts as a header (# Cell N: ...)
CELL_SPLIT_RE = re.compile(
    r"(?m)"
    r"(?=^# -{3,})"           # # --- section dividers
    r"|(?=^# %%)"             # VS Code / Spyder cell markers
    r"|(?=^# In\[)"           # Spyder input cell markers
    r"|(?=^# Cell \d+)",      # explicit Cell N: markers
)

chunks = CELL_SPLIT_RE.split(raw)

# Strip the module docstring and treat it as first markdown cell
cells = []

def is_comment_only(text: str) -> bool:
    """Return True if every non-blank line starts with #."""
    lines = [l for l in text.splitlines() if l.strip()]
    return bool(lines) and all(l.lstrip().startswith("#") for l in lines)

def strip_comment_prefix(text: str) -> str:
    """Remove leading '# ' or '#' from every line."""
    out = []
    for line in text.splitlines(keepends=True):
        if line.startswith("# "):
            out.append(line[2:])
        elif line.startswith("#"):
            out.append(line[1:])
        else:
            out.append(line)
    return "".join(out)

def make_code_cell(source: str) -> dict:
    lines = [l + ("\n" if not l.endswith("\n") else "") for l in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }

def make_markdown_cell(source: str) -> dict:
    lines = [l + ("\n" if not l.endswith("\n") else "") for l in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }

# Handle the module docstring (triple-quoted) at the very top
first_chunk = chunks[0]
doc_match = re.match(r'^\s*"""(.*?)"""', first_chunk, re.DOTALL)
if doc_match:
    docstring_text = doc_match.group(1).strip()
    cells.append(make_markdown_cell(docstring_text))
    rest = first_chunk[doc_match.end():].lstrip("\n")
    if rest.strip():
        chunks[0] = rest
    else:
        chunks.pop(0)

# Process remaining chunks
for chunk in chunks:
    chunk = chunk.strip("\n")
    if not chunk.strip():
        continue

    if is_comment_only(chunk):
        # Pure comment block → markdown cell
        md_text = strip_comment_prefix(chunk).strip()
        if md_text:
            cells.append(make_markdown_cell(md_text))
    else:
        # Mixed or code block — check if it starts with a comment header
        lines = chunk.splitlines()
        header_lines  = []
        code_lines    = []
        in_header     = True

        for line in lines:
            if in_header and (line.startswith("#") or not line.strip()):
                header_lines.append(line)
            else:
                in_header = False
                code_lines.append(line)

        # Emit header as markdown if meaningful
        header_text = strip_comment_prefix("\n".join(header_lines)).strip()
        if header_text:
            cells.append(make_markdown_cell(header_text))

        code_text = "\n".join(code_lines).strip()
        if code_text:
            cells.append(make_code_cell(code_text))

# ── assemble notebook ────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    },
    "cells": cells,
}

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)

print(f"Converted  : {input_path}")
print(f"Output     : {output_path}")
print(f"Cells found: {len(cells)}")
