"""Checagem de imports (C1-C3, risco "uso indevido de funcoes prontas").

Uso:  python tools/check_imports.py   (sai com codigo 1 se houver violacao)

Regras: em src/ so NumPy, Pandas, Matplotlib e a biblioteca padrao, com as excecoes
registradas abaixo; cv2, scipy e skimage nunca aparecem fora de tests/ (exceto cv2 em
src/io_utils.py, so para ler e gravar arquivos).
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STDLIB = set(sys.stdlib_module_names)
BASE = {"numpy", "pandas", "matplotlib", "src"}
FORBIDDEN_OUTSIDE_TESTS = {"scipy", "skimage"}

# Excecoes explicitas (C2).
EXTRA = {
    "src/io_utils.py": {"cv2", "yaml"},
    "src/models.py": {"sklearn", "joblib"},
    "src/evaluation.py": {"sklearn"},
    "src/splits.py": {"sklearn"},
    "data/download_dataset.py": {"huggingface_hub"},
    "data/build_manifest.py": {"download_dataset"},
    "scripts/bhd_only.py": {"run_experiments"},
}
DIR_EXTRA = {
    "app": {"streamlit"},
    "scripts": {"nbformat", "nbclient"},
}
CHECKED_DIRS = ("src", "data", "scripts", "app")


def top_imports(path: Path) -> set[str]:
    """Nomes de pacote de nivel superior importados por um arquivo (imports relativos ignorados)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def violations() -> list[str]:
    out = []
    for d in CHECKED_DIRS:
        for path in sorted((ROOT / d).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            allowed = BASE | EXTRA.get(rel, set()) | DIR_EXTRA.get(d, set())
            for name in top_imports(path):
                if name in STDLIB:
                    continue
                if name in FORBIDDEN_OUTSIDE_TESTS or name not in allowed:
                    out.append(f"{rel}: import proibido '{name}'")
    return out


def main() -> None:
    v = violations()
    for line in v:
        print(line)
    print("imports ok" if not v else f"{len(v)} violacao(oes)")
    sys.exit(1 if v else 0)


if __name__ == "__main__":
    main()
