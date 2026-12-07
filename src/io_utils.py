"""Leitura e escrita de imagens e de arquivos de configuracao.

Unico modulo de src/ autorizado a importar OpenCV (C2), usado apenas para
decodificar e codificar arquivos de imagem. PyYAML e usado aqui para ler a
configuracao (excecao registrada em tools/check_imports.py).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    """Resolve um caminho relativo a raiz do projeto."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _to_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Converte imagens decodificadas para RGB uint8."""

    img = np.asarray(img)

    if img.size == 0:
        raise ValueError("Imagem vazia.")
    
    if img.ndim not in (2, 3):
        raise ValueError(f"Dimensões inválidas: {img.shape}")
    
    # Conversão de profundidade
    if img.dtype == np.uint16:
        img = np.round(img.astype(np.float64) / 257.0).astype(np.uint8)

    elif np.issubdtype(img.dtype, np.floating):
        if not np.isfinite(img).all():
            raise ValueError("Imagem contém NaN ou infinito.")
        
        if img.min() < 0 or img.max() > 1:
            raise ValueError("Imagem float fora do intervalo [0, 1].")
        
        img = np.round(img * 255).astype(np.uint8)

    elif img.dtype != np.uint8:
        raise ValueError(f"Tipo de imagem não suportado: {img.dtype}")

    # Conversão dos canais
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)

    elif img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)

    elif img.shape[2] == 4:
        if np.any(img[..., 3] != 255):
            raise ValueError("Imagem contém pixels transparentes.")
        
        img = img[..., :3]

    elif img.shape[2] != 3:
        raise ValueError(f"Quantidade de canais inválida: {img.shape[2]}")
    
    return np.ascontiguousarray(img[..., ::-1])


def decode_image_bytes(buf: bytes) -> np.ndarray:
    """Decodifica bytes de uma imagem em RGB uint8."""

    if not buf:
        raise IOError("Arquivo de imagem vazio.")

    data = np.frombuffer(buf, dtype=np.uint8)

    try:
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise IOError("Falha na decodificação da imagem.") from exc
    if img is None:
        raise IOError("Não foi possível decodificar a imagem.")

    return _to_rgb_uint8(img)


def read_image_uint8(path: str | Path) -> np.ndarray:
    """Lê uma imagem do disco como RGB uint8."""

    p = resolve_path(path)

    try:
        return decode_image_bytes(p.read_bytes())
    except (OSError, ValueError) as exc:
        raise IOError(f"Imagem ilegível, inválida ou corrompida: {p}") from exc


def read_image(path: str | Path) -> np.ndarray:
    """Le uma imagem como RGB float64 em [0, 1] (convencao da secao 7)."""
    return read_image_uint8(path).astype(np.float64) / 255.0


def write_image(path: str | Path, img: np.ndarray) -> None:
    """Grava imagem RGB (float em [0, 1] ou uint8) ou cinza no disco."""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    if arr.ndim == 3:
        arr = np.ascontiguousarray(arr[..., ::-1])
    ok, enc = cv2.imencode(p.suffix or ".png", arr)
    if not ok:
        raise IOError(f"falha ao codificar {p}")
    enc.tofile(str(p))


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Lê um arquivo YAML de configuração."""
    p = resolve_path(path)
    with open(p, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Configuração YAML inválida: {p}")
    return data


def load_config(path: str | Path = "configs/pipeline.yaml") -> dict[str, Any]:
    """Carrega a configuracao do pipeline e anexa o mapeamento de rotulos."""
    cfg = load_yaml(path)
    cfg["labels"] = load_yaml("configs/labels.yaml")
    return cfg


def save_json(path: str | Path, obj: Any) -> None:
    """Grava JSON com indentacao (converte tipos NumPy)."""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def _default(o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=_default)


def load_json(path: str | Path) -> Any:
    """Le um arquivo JSON."""
    with open(resolve_path(path), encoding="utf-8") as fh:
        return json.load(fh)