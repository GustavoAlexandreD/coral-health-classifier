"""Pre-processamento manual (RF-05): corte, redimensionamento, balanco de branco e cor.

Convencao: imagens RGB float64 em [0, 1] com forma (H, W, 3); tamanhos sao
(altura, largura).
"""
from __future__ import annotations

import numpy as np

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114])  # D-006


def center_crop_square(img: np.ndarray) -> np.ndarray:
    """Recorta o maior quadrado central (D-013)."""
    h, w = img.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    return img[top:top + s, left:left + s].copy()


def _black_mask(img: np.ndarray, black_thr: float) -> np.ndarray:
    return (img.max(axis=-1) if img.ndim == 3 else img) <= black_thr


def _corner_flags(black: np.ndarray) -> list[bool]:
    """Cantos (sup-esq, sup-dir, inf-esq, inf-dir) totalmente pretos num bloco k x k."""
    k = max(2, min(black.shape) // 40)
    return [bool(black[:k, :k].all()), bool(black[:k, -k:].all()),
            bool(black[-k:, :k].all()), bool(black[-k:, -k:].all())]


def _edge_runs(black: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = black.shape[1]
    full = black.all(axis=1)
    left = np.where(full, n, np.argmin(black, axis=1))
    right = np.where(full, n, np.argmin(black[:, ::-1], axis=1))
    return left, right


def _square_vertices(black: np.ndarray) -> np.ndarray | None:
    """Pontos extremos (x, y) do conteudo: cima, direita, baixo, esquerda."""
    content = ~black
    rows = np.where(content.sum(axis=1) >= 2)[0]
    cols = np.where(content.sum(axis=0) >= 2)[0]
    if len(rows) < 4 or len(cols) < 4:
        return None
    yt, yb, xl, xr = rows[0], rows[-1], cols[0], cols[-1]
    return np.array([(np.where(content[yt])[0].mean(), yt), (xr, np.where(content[:, xr])[0].mean()),
                     (np.where(content[yb])[0].mean(), yb), (xl, np.where(content[:, xl])[0].mean())],
                    dtype=np.float64)

def _rotation_border_score(black: np.ndarray, angle: float) -> float:
    """Compara as bordas pretas com um padrão de rotação."""

    h, w = black.shape
    y, x = np.indices((h, w), dtype=np.float64)

    x -= (w - 1) / 2.0
    y -= (h - 1) / 2.0

    theta = np.radians(angle)

    xr = np.cos(theta) * x + np.sin(theta) * y
    yr = -np.sin(theta) * x + np.cos(theta) * y

    half = min(h, w) / 2.0
    expected = ((np.abs(xr) > half) | (np.abs(yr) > half))
    union = np.count_nonzero(black | expected)

    if union == 0:
        return 0.0
    intersection = np.count_nonzero(black & expected)

    return float(intersection / union)


def estimate_rotation(img: np.ndarray, black_thr: float = 0.02) -> tuple[float, float, tuple | None]:
    """Estima a rotacao de um quadrado de conteudo com cantos pretos (aumento por rotacao, D-018).

    Metodo principal: os pontos extremos do conteudo sao os vertices do quadrado girado; o angulo
    vem da aresta cima->direita (reduzido a (-45, 45]) e o lado e a media das quatro arestas, o que
    vale tambem quando o quadrado foi reduzido. Se os vertices nao formam um quadrado (conteudo
    cortado pela borda), usa a area preta encostada nas bordas: f = 2 p (s - p) / s^2,
    p = s (1 - sqrt(1 - 2f)) / 2, angulo = atan(p / (s - p)), lado = s / (cos + sen); sinal ambiguo.
    Devolve (angulo em graus, lado / s, centro (x, y) ou None); (0, 1, None) se nao houver rotacao.
    """
    h, w = img.shape[:2]
    s = min(h, w)
    black = _black_mask(img, black_thr)
    if black.all():
        return 0.0, 1.0, None
    if h != w or sum(_corner_flags(black)) < 3:
        return 0.0, 1.0, None
    v = _square_vertices(black)
    if v is not None:
        edges = np.roll(v, -1, axis=0) - v
        lens = np.hypot(edges[:, 0], edges[:, 1])

        d1 = np.hypot(*(v[2] - v[0]))
        d2 = np.hypot(*(v[3] - v[1]))

        if lens.min() > 0.25 * s and min(d1, d2) > 1e-12:
            # Cosseno dos ângulos entre arestas consecutivas
            next_edges = np.roll(edges, -1, axis=0)
            cos_angles = np.abs(np.sum(edges * next_edges, axis=1) / (lens * np.roll(lens, -1)))

            valid_square = (lens.max() / lens.min() < 1.1 and max(d1, d2) / min(d1, d2) < 1.1 and cos_angles.max() < 0.15)

            if valid_square:
                phi = float(np.degrees(np.arctan2(edges[0, 1], edges[0, 0])))
                ang = (phi + 45.0) % 90.0 - 45.0

                if abs(ang) >= 0.5:
                    return (ang, float(lens.mean() / s), (float(v[:, 0].mean()), float(v[:, 1].mean())))
    left, right = _edge_runs(black)
    f = float(np.minimum(left + right, s).sum()) / (s * s)
    if f <= 0.005:
        return 0.0, 1.0, None
    p = s * (1.0 - np.sqrt(1.0 - 2.0 * min(f, 0.5))) / 2.0
    theta = np.arctan2(p, s - p)
    angle = float(np.degrees(theta))
    score = max(_rotation_border_score(black, angle), _rotation_border_score(black, -angle))
    if score < 0.65:
        return 0.0, 1.0, None
    return float(np.degrees(theta)), float(1.0 / (np.cos(theta) + np.sin(theta))), None


def _bilinear_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Interpolacao bilinear de img nas coordenadas (x = coluna, y = linha), ja dentro da imagem."""
    hh, ww = img.shape[:2]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, ww - 1), np.minimum(y0 + 1, hh - 1)
    fx, fy = x - x0, y - y0
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = (1 - fx) * img[y0, x0] + fx * img[y0, x1]
    bottom = (1 - fx) * img[y1, x0] + fx * img[y1, x1]
    return (1 - fy) * top + fy * bottom


def rotate_crop(img: np.ndarray, angle_deg: float, scale: float, out_size: int | None = None,
                center: tuple[float, float] | None = None) -> np.ndarray:
    """Amostra o quadrado de lado scale * s girado de angle_deg graus em torno de center (x, y)."""
    s = img.shape[0]
    a = scale * s
    n = out_size or max(1, int(round(a)))
    cx, cy = center if center is not None else (s / 2.0 - 0.5, s / 2.0 - 0.5)
    u = (np.arange(n) + 0.5) / n * a - a / 2.0
    uu, vv = np.meshgrid(u, u)  # x (coluna), y (linha) relativos ao centro
    t = np.radians(angle_deg)
    x = np.clip(np.cos(t) * uu - np.sin(t) * vv + cx, 0, s - 1)
    y = np.clip(np.sin(t) * uu + np.cos(t) * vv + cy, 0, s - 1)
    return _bilinear_sample(img, x, y)


def unshear_rows(img: np.ndarray, black_thr: float = 0.02, margin: float = 0.03) -> np.ndarray | None:
    """Desfaz cisalhamento horizontal (paralelogramo com cantos pretos opostos, D-018).

    As bordas laterais do conteudo sao retas paralelas (ajuste por minimos quadrados); o trecho
    valido de cada linha e reamostrado para a largura toda. None se o padrao nao for esse.
    """
    s = img.shape[1]
    black = _black_mask(img, black_thr)
    left, right = _edge_runs(black)
    rows = np.arange(len(left), dtype=np.float64)
    ok = (s - left - right) > 0.3 * s
    if ok.sum() < 0.8 * len(left):
        return None
    a_l = np.polyfit(rows[ok], left[ok], 1)
    a_r = np.polyfit(rows[ok], s - right[ok], 1)
    resid = (np.abs(np.polyval(a_l, rows[ok]) - left[ok]).mean()
             + np.abs(np.polyval(a_r, rows[ok]) - (s - right[ok])).mean())
    if abs(a_l[0]) * len(left) < 0.05 * s or resid > 0.03 * s or abs(a_l[0] - a_r[0]) > 0.05:
        return None
    lo, hi = np.polyval(a_l, rows), np.polyval(a_r, rows)
    pad = margin * (hi - lo)
    lo, hi = lo + pad, hi - pad
    t = (np.arange(s) + 0.5) / s
    x = np.clip(lo[:, None] + t[None, :] * (hi - lo)[:, None] - 0.5, 0, s - 1)
    y = np.broadcast_to(rows[:, None], x.shape)
    return _bilinear_sample(img, x, y)


def derotate(img: np.ndarray, black_thr: float = 0.02, margin: float = 0.03) -> tuple[np.ndarray, float]:
    """Desfaz aumentos geometricos com cantos pretos (D-018), devolvendo so o conteudo valido.

    - rotacao (3 ou 4 cantos pretos): recorta o quadrado girado (sinal ambiguo no metodo da area:
      fica o recorte com menos pixels pretos);
    - cisalhamento (2 cantos opostos pretos): reamostra o trecho valido de cada linha ou coluna.
    Devolve (imagem, angulo em graus); cisalhamento devolve nan; sem artefato, (copia, 0.0).
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim < 2 or img.shape[0] != img.shape[1]:
        return img.copy(), 0.0
    black = _black_mask(img, black_thr)
    if black.all():
        return img.copy(), 0.0
    corners = _corner_flags(black)
    if sum(corners) >= 3:
        theta, scale, center = estimate_rotation(img, black_thr)
        if theta != 0.0:
            cands = (theta,) if center is not None else (theta, -theta)
            best, best_black, best_angle = None, np.inf, 0.0
            for ang in cands:
                out = rotate_crop(img, ang, scale * (1.0 - margin), center=center)
                nb = float(_black_mask(out, black_thr).mean())
                if nb < best_black:
                    best, best_black, best_angle = out, nb, ang
            return best, float(best_angle)
    if (corners[0] and corners[3]) != (corners[1] and corners[2]):
        out = unshear_rows(img, black_thr, margin)
        if out is None:  # cisalhamento vertical: o mesmo na transposta
            t = unshear_rows(img.swapaxes(0, 1), black_thr, margin)
            out = None if t is None else t.swapaxes(0, 1)
        if out is not None:
            return out, float("nan")
    return img.copy(), 0.0


def area_weights(n_in: int, n_out: int) -> np.ndarray:
    """Matriz (n_out, n_in) da media por area: peso = fracao do pixel de origem coberta.

    O pixel de saida i cobre o intervalo [i*s, (i+1)*s) da origem, com s = n_in/n_out;
    cada linha soma 1 e os pesos sao fracionarios quando s nao e inteiro.
    """
    scale = n_in / n_out
    starts = np.arange(n_out) * scale
    ends = starts + scale
    j = np.arange(n_in)
    overlap = np.minimum(ends[:, None], j[None, :] + 1.0) - np.maximum(starts[:, None], j[None, :])
    return np.clip(overlap, 0.0, None) / scale


def bilinear_weights(n_in: int, n_out: int) -> np.ndarray:
    """Matriz (n_out, n_in) da interpolacao linear com convencao de centro de pixel."""
    scale = n_in / n_out
    x = np.clip((np.arange(n_out) + 0.5) * scale - 0.5, 0.0, n_in - 1.0)
    x0 = np.minimum(np.floor(x).astype(int), n_in - 1)
    x1 = np.minimum(x0 + 1, n_in - 1)
    fx = x - x0
    w = np.zeros((n_out, n_in))
    rows = np.arange(n_out)
    np.add.at(w, (rows, x0), 1.0 - fx)
    np.add.at(w, (rows, x1), fx)
    return w


def _apply_separable(img: np.ndarray, wh: np.ndarray, ww: np.ndarray) -> np.ndarray:
    """Aplica Wh @ img @ Ww.T em imagem 2D ou em cada canal de uma imagem 3D."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        return wh @ img @ ww.T
    return np.einsum("ih,hwc,jw->ijc", wh, img, ww, optimize=True)


def resize_area(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Reducao por media de area com antialiasing (D-015), vetorizada por matrizes."""
    h, w = img.shape[:2]
    return _apply_separable(img, area_weights(h, size[0]), area_weights(w, size[1]))


def resize_bilinear(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Interpolacao bilinear (usada na ampliacao)."""
    h, w = img.shape[:2]
    return _apply_separable(img, bilinear_weights(h, size[0]), bilinear_weights(w, size[1]))


def resize_image(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Redimensiona: media por area em eixo que reduz, bilinear em eixo que amplia (D-015)."""
    h, w = img.shape[:2]
    if (h, w) == tuple(size):
        return np.asarray(img, dtype=np.float64).copy()

    def _w(n_in: int, n_out: int) -> np.ndarray:
        if n_out == n_in:
            return np.eye(n_in)
        return area_weights(n_in, n_out) if n_out < n_in else bilinear_weights(n_in, n_out)

    return _apply_separable(img, _w(h, size[0]), _w(w, size[1]))


def gray_world(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Balanço de branco Gray World com intensidade ajustável."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha deve estar entre 0 e 1.")

    img = np.asarray(img, dtype=np.float64)

    if alpha == 0.0:
        return img.copy()

    means = img.reshape(-1, 3).mean(axis=0)
    gain = np.where(means > 1e-12, means.mean() / np.maximum(means, 1e-12), 1.0)
    corrected = np.clip(img * gain, 0.0, 1.0)

    return np.clip((1.0 - alpha) * img + alpha * corrected, 0.0, 1.0)


def red_compensation(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Compensa o vermelho absorvido pela agua usando o verde (G e B ficam iguais).

    R' = R + alpha * max(media_G - media_R, 0) * (1 - R) * G.
    """
    r, g = img[..., 0], img[..., 1]
    diff = max(float(g.mean() - r.mean()), 0.0)
    out = img.copy()
    out[..., 0] = np.clip(r + alpha * diff * (1.0 - r) * g, 0.0, 1.0)
    return out


def rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    """RGB -> HSV com H em [0, 360) graus e S, V em [0, 1] (D-005)."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    v = np.max(img, axis=-1)
    mn = np.min(img, axis=-1)
    delta = v - mn
    s = np.where(v > 0, delta / np.where(v > 0, v, 1.0), 0.0)
    safe = np.where(delta > 0, delta, 1.0)
    h = np.select(
        [delta == 0, v == r, v == g],
        [0.0, 60.0 * (g - b) / safe, 120.0 + 60.0 * (b - r) / safe],
        default=240.0 + 60.0 * (r - g) / safe,
    )
    h = np.mod(h, 360.0)
    return np.stack([h, s, v], axis=-1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """HSV (H em graus) -> RGB em [0, 1]."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    c = v * s
    hp = np.mod(h, 360.0) / 60.0
    x = c * (1.0 - np.abs(np.mod(hp, 2.0) - 1.0))
    m = v - c
    sector = np.floor(hp).astype(int) % 6
    z = np.zeros_like(c)
    r = np.choose(sector, [c, x, z, z, x, c])
    g = np.choose(sector, [x, c, c, x, z, z])
    b = np.choose(sector, [z, z, x, c, c, x])
    return np.stack([r + m, g + m, b + m], axis=-1)


def rgb_to_gray(img: np.ndarray, quantize: bool = True) -> np.ndarray:
    """Cinza Y = 0,299 R + 0,587 G + 0,114 B em [0, 1], quantizado em 8 bits (D-006)."""
    if img.ndim == 2:
        y = np.asarray(img, dtype=np.float64)
    else:
        y = img[..., 0] * GRAY_WEIGHTS[0] + img[..., 1] * GRAY_WEIGHTS[1] + img[..., 2] * GRAY_WEIGHTS[2]
    return np.round(y * 255.0) / 255.0 if quantize else y


def to_uint8(x: np.ndarray) -> np.ndarray:
    """Quantiza um array em [0, 1] para inteiros 0-255."""
    return np.clip(np.round(np.asarray(x) * 255.0), 0, 255).astype(np.uint8)


def normalize01(x: np.ndarray) -> np.ndarray:
    """Normalizacao min-max para [0, 1]; array constante vira zeros."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)