"""Dominio da frequencia e compressao (RF-07): DCT, quantizacao JPEG, Huffman, PSNR, phash.

Blocos sao guardados como array (nby, nbx, 8, 8). O cinza entra na DCT em blocos
na escala 0-255 com deslocamento de -128, como no JPEG.
"""
from __future__ import annotations

import heapq
import itertools

import numpy as np

from .preprocessing import resize_area

# Tabela de luminancia do JPEG (Wallace, 1992).
JPEG_LUMA_TABLE = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float64)

PSNR_CAP = 100.0  # valor gravado quando a reconstrucao e exata (MSE = 0)


def dct_matrix(n: int = 8) -> np.ndarray:
    """Matriz ortonormal da DCT-II: C[k, i] = a(k) cos(pi (2i+1) k / 2n)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    alpha = np.full((n, 1), np.sqrt(2.0 / n))
    alpha[0, 0] = np.sqrt(1.0 / n)
    return alpha * c


def dct2_full(gray: np.ndarray) -> np.ndarray:
    """DCT 2D da imagem inteira (C_h @ X @ C_w.T); usada pelo phash."""
    x = np.asarray(gray, dtype=np.float64)
    return dct_matrix(x.shape[0]) @ x @ dct_matrix(x.shape[1]).T


def _crop_to_blocks(gray: np.ndarray, block: int) -> np.ndarray:
    gray = np.asarray(gray, dtype=np.float64)
    if gray.ndim != 2:
        raise ValueError("A imagem deve estar em tons de cinza")
    if block <= 0:
        raise ValueError("O tamanho do bloco deve ser positivo")
    h, w = gray.shape
    if h < block or w < block:
        raise ValueError("Imagem menor que o tamanho do bloco")
    return gray[:h - h % block, :w - w % block]


def dct2_blocks(gray: np.ndarray, block: int = 8) -> np.ndarray:
    """DCT 2D em blocos (recorta para multiplo do bloco); saida (nby, nbx, b, b)."""
    x = _crop_to_blocks(gray, block)
    h, w = x.shape
    blocks = x.reshape(h // block, block, w // block, block).transpose(0, 2, 1, 3)
    c = dct_matrix(block)
    return c @ blocks @ c.T


def idct2_blocks(coefs: np.ndarray, block: int = 8) -> np.ndarray:
    """Inversa da DCT em blocos: (nby, nbx, b, b) -> imagem (nby*b, nbx*b)."""
    c = dct_matrix(block)
    blocks = c.T @ coefs @ c
    nby, nbx = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3).reshape(nby * block, nbx * block)


def zigzag_indices(n: int = 8) -> np.ndarray:
    """Pares (linha, coluna) na ordem zigue-zague do JPEG."""
    order = []
    for s in range(2 * n - 1):
        rows = list(range(max(0, s - n + 1), min(s, n - 1) + 1))
        if s % 2 == 0:
            rows.reverse()
        order.extend((r, s - r) for r in rows)
    return np.array(order)


def scaled_table(table: np.ndarray, quality: int) -> np.ndarray:
    """Escala a tabela de quantizacao pela qualidade (regra do IJG), passo minimo 1."""
    quality = int(np.clip(quality, 1, 100))
    s = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    scaled = np.floor((table * s + 50.0) / 100.0)
    return np.clip(scaled, 1.0, 255.0)


def quantize(coefs: np.ndarray, table: np.ndarray = JPEG_LUMA_TABLE, quality: int = 50) -> np.ndarray:
    """Quantizacao tipo JPEG: round(coef / passo)."""
    return np.round(coefs / scaled_table(table, quality)).astype(np.int32)


def dequantize(q: np.ndarray, table: np.ndarray = JPEG_LUMA_TABLE, quality: int = 50) -> np.ndarray:
    """Desquantizacao: q * passo."""
    return q.astype(np.float64) * scaled_table(table, quality)


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("As imagens devem possuir as mesmas dimensões")
    if a.size == 0:
        raise ValueError("As imagens não podem estar vazias")
    if peak <= 0:
        raise ValueError("O valor de pico deve ser positivo")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(peak ** 2 / mse))


def compression_ratio(q: np.ndarray) -> float:
    """Estima a compressibilidade pela esparsidade dos coeficientes.

    Não representa uma taxa real de compressão em bytes.
    """
    q = np.asarray(q)

    if q.size == 0:
        raise ValueError("Array de coeficientes vazio.")

    return float(q.size / max(int(np.count_nonzero(q)), 1))


def huffman_code_lengths(freqs: dict) -> dict:
    """Comprimento do codigo de Huffman de cada simbolo (heapq; 1 bit se ha 1 simbolo)."""
    if len(freqs) == 1:
        return {next(iter(freqs)): 1}
    counter = itertools.count()
    heap = [(f, next(counter), [s]) for s, f in freqs.items()]
    heapq.heapify(heap)
    lengths = {s: 0 for s in freqs}
    while len(heap) > 1:
        f1, _, s1 = heapq.heappop(heap)
        f2, _, s2 = heapq.heappop(heap)
        for s in s1 + s2:
            lengths[s] += 1
        heapq.heappush(heap, (f1 + f2, next(counter), s1 + s2))
    return lengths


def huffman_bits(q: np.ndarray) -> int:
    """Tamanho estimado em bits da codificacao de Huffman dos coeficientes (sem a tabela)."""
    values, counts = np.unique(np.asarray(q).ravel(), return_counts=True)
    if values.size == 0:
        return 0
    if values.size == 1:
        return int(counts[0])
    # Soma dos pesos dos nos internos = soma(freq * comprimento): evita guardar listas.
    heap = [int(c) for c in counts]
    heapq.heapify(heap)
    total = 0
    while len(heap) > 1:
        merged = heapq.heappop(heap) + heapq.heappop(heap)
        total += merged
        heapq.heappush(heap, merged)
    return total


def compression_ratio_huffman(q: np.ndarray, n_pixels: int) -> float:
    """Taxa estimada de compressão por Huffman.

    Considera somente os bits dos símbolos codificados,
    sem tabelas, cabeçalhos ou metadados.
    """
    if n_pixels <= 0:
        raise ValueError("n_pixels deve ser positivo.")

    bits = huffman_bits(q)

    if bits <= 0:
        raise ValueError("Não existem coeficientes codificados.")

    return float(8.0 * n_pixels / bits)


def huffman_bpp(q: np.ndarray, n_pixels: int) -> float:
    """Quantidade estimada de bits codificados por pixel."""

    if n_pixels <= 0:
        raise ValueError("n_pixels deve ser positivo.")

    return float(huffman_bits(q) / n_pixels)

def compression_stats(gray: np.ndarray, qualities=(10, 50, 90)) -> dict:
    """PSNR, razao de compressao e razao por Huffman para cada qualidade.

    `gray` em [0, 1]; e levado a 0-255, recortado para multiplo de 8 e deslocado de -128.
    """
    orig = _crop_to_blocks(np.asarray(gray, float) * 255.0, 8)
    coefs = dct2_blocks(orig - 128.0)
    out = {}
    for qual in qualities:
        q = quantize(coefs, JPEG_LUMA_TABLE, qual)
        rec = np.clip(np.round(idct2_blocks(dequantize(q, JPEG_LUMA_TABLE, qual)) + 128.0), 0, 255)
        out[f"psnr_q{qual}"] = min(psnr(orig, rec), PSNR_CAP)
        out[f"cr_q{qual}"] = compression_ratio(q)
        out[f"crh_q{qual}"] = compression_ratio_huffman(q, orig.size)
    return out


BAND_SLICES = {"low": slice(1, 6), "mid": slice(6, 21), "high": slice(21, 64)}  # D-009


def zigzag_energy(coefs: np.ndarray, block_mask: np.ndarray | None = None) -> np.ndarray:
    """Energia (soma de quadrados) por posicao do zigue-zague, somada sobre os blocos."""
    c = coefs.reshape(-1, coefs.shape[-2], coefs.shape[-1])
    if block_mask is not None:
        sel = np.asarray(block_mask, bool).ravel()
        if sel.any():
            c = c[sel]
    zz = zigzag_indices(coefs.shape[-1])
    return (c[:, zz[:, 0], zz[:, 1]] ** 2).sum(axis=0)


def band_energy(coefs: np.ndarray, block_mask: np.ndarray | None = None) -> np.ndarray:
    """Frações da energia AC nas bandas baixa, média e alta.

    Utiliza a divisão de bandas definida para blocos 8x8.
    """
    coefs = np.asarray(coefs, dtype=np.float64)

    if coefs.ndim != 4 or coefs.shape[-2:] != (8, 8):
        raise ValueError("band_energy requer coeficientes em blocos 8x8.")
    if coefs.size == 0:
        raise ValueError("Não existem blocos DCT.")

    e = zigzag_energy(coefs, block_mask)
    ac = float(e[1:].sum())

    if ac <= 1e-12:
        return np.array([1.0, 0.0, 0.0])
    return np.array([e[s].sum() / ac for s in BAND_SLICES.values()], dtype=np.float64)


def phash_bits(gray: np.ndarray) -> np.ndarray:
    """Hash perceptual (64 bits): cinza -> area 32x32 -> DCT inteira -> bloco 8x8 > mediana AC."""
    small = resize_area(np.asarray(gray, float), (32, 32))
    low = dct2_full(small)[:8, :8].ravel()
    return low > np.median(low[1:])


def phash_hex(gray: np.ndarray) -> str:
    """phash como 16 digitos hexadecimais."""
    bits = phash_bits(gray).astype(np.uint8)
    return "".join(f"{int(''.join(map(str, bits[i:i + 4])), 2):x}" for i in range(0, 64, 4))


def dihedral_variants(img: np.ndarray) -> list[np.ndarray]:
    """As 8 versoes de img pelo grupo diedral do quadrado (4 rotacoes de 90 graus, com e sem espelho)."""
    out = []
    for flip in (False, True):
        base = img[:, ::-1] if flip else img
        out += [np.rot90(base, k) for k in range(4)]
    return out


def phash_dihedral_hex(gray: np.ndarray) -> list[str]:
    """phash das 8 versoes diedrais (indice 0 = imagem original), para distancia invariante (D-018)."""
    return [phash_hex(v) for v in dihedral_variants(np.asarray(gray, float))]


def hex_to_bits(h: str) -> np.ndarray:
    """Converte phash hexadecimal em vetor booleano de 64 posicoes."""
    return np.array([b == "1" for b in bin(int(h, 16))[2:].zfill(64)], dtype=bool)