"""Assemble tinystories_deepseek_components.ipynb from the cell modules."""
import json
import re
import sys
from pathlib import Path

import cells_deepseek as D
import cells_intro as I
import cells_models as M
import cells_train as T

OUT = Path(__file__).parent / "tinystories_deepseek_components.ipynb"
CELLS = [
    ("md", I.INTRO), ("md", I.SETUP_MD), ("code", I.SETUP), ("md", I.DATA_MD),
    ("code", I.DATA), ("code", I.BATCH), ("md", M.GPT_MD), ("code", M.GPT),
    ("md", M.PARTS_MD), ("code", M.PARTS), ("md", M.MLA_MD), ("code", M.MLA),
    ("md", M.MOE_MD), ("code", M.MOE), ("md", D.MODEL_MD), ("code", D.MODEL),
    ("md", D.COUNT_MD), ("code", D.COUNT), ("md", D.CHECK_MD), ("code", D.CHECK),
    ("md", T.TRAIN_MD), ("code", T.TRAIN), ("code", T.RUN_GPT), ("code", T.RUN_DS),
    ("md", T.PLOT_MD), ("code", T.PLOT), ("code", T.TABLE), ("md", T.SAMPLE_MD),
    ("code", T.SAMPLE), ("md", T.END),
]
BANNED = re.compile("[\u2013\u2014]")


def cell(kind, src):
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": lines}


def main():
    bad = [i for i, (_, s) in enumerate(CELLS) if BANNED.search(s)]
    if bad:
        sys.exit(f"em or en dash in cells {bad}")
    nb = {"cells": [cell(k, s) for k, s in CELLS],
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.name}: {len(CELLS)} cells")


if __name__ == "__main__":
    main()
