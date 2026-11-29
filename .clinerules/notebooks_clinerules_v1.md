# Jupyter notebooks

- .ipynb files are JSON. Never edit them with string ops, regex, or
  hand-written JSON.
- This repo uses jupytext pairing. Edit the paired .py file. Do NOT open,
  read, or write the .ipynb directly.
- After editing the .py, run: jupytext --sync <name>.ipynb
- If nbformat-based work is unavoidable, use nbformat; never raw json.load
  plus manual dict surgery.