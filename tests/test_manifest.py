"""Testes do manifest (secao 5.2): coerencia com o nome do arquivo, duplicatas e hashes."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.frequency import phash_dihedral_hex, phash_hex
from src.io_utils import load_config, read_image, resolve_path
from src.preprocessing import center_crop_square, derotate, resize_area, rgb_to_gray

sys.path.insert(0, str(resolve_path("data")))
from download_dataset import parse_name  # noqa: E402


def test_parse_name():
    labels = load_config()["labels"]
    assert parse_name("unhealthy_hbd_97.png", labels) == ("bleached", "BHD", "97")
    assert parse_name("dead_eilat_T01.jpg", labels) == ("dead", "EILAT", "T01")
    assert parse_name("healthy_bu_3.png", labels) == ("healthy", "BU", "3")


@pytest.fixture
def manifest():
    p = resolve_path("data/manifest.csv")
    if not p.exists():
        pytest.skip("manifest ainda nao gerado")
    return pd.read_csv(p)


def test_manifest_columns_and_names(manifest):
    cols = {"image_id", "path", "label", "source_dataset", "source_group", "split", "width", "height",
            "format", "sha256", "phash", "phash_d8", "augmentation", "rotation_deg", "mean_brightness"}
    assert cols <= set(manifest.columns)
    labels = load_config()["labels"]
    for r in manifest.sample(50, random_state=0).itertuples():
        lab, src, _ = parse_name(Path(r.path).name, labels)
        assert (lab, src) == (r.label, r.source_dataset)
    assert manifest["sha256"].is_unique
    assert manifest["mean_brightness"].between(0, 1).all()


def test_hashes_reproducible(manifest):
    r = manifest.iloc[0]
    if not resolve_path(r.path).exists():
        pytest.skip("imagens nao baixadas")
    assert hashlib.sha256(resolve_path(r.path).read_bytes()).hexdigest() == r.sha256
    img = read_image(r.path)
    canon, _ = derotate(center_crop_square(img))  # D-018: phash da imagem canonica
    d8 = phash_dihedral_hex(rgb_to_gray(canon))
    assert d8[0] == r.phash
    assert ";".join(d8) == r.phash_d8


def test_phash_same_image_close_sizes(manifest):
    r = manifest[manifest["width"] > 200].iloc[0]
    if not resolve_path(r.path).exists():
        pytest.skip("imagens nao baixadas")
    g = rgb_to_gray(read_image(r.path))
    a, b = phash_hex(g), phash_hex(resize_area(g, (200, 200)))
    assert bin(int(a, 16) ^ int(b, 16)).count("1") <= 4
