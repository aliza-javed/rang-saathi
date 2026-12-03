import numpy as np
from PIL import Image

from rang_saathi import color_name, extract_colors, rotate_hue


def test_color_name_finds_closest():
    assert color_name((0, 0, 0)) == "Black (Kaala)"
    assert color_name((250, 250, 250)) == "White (Safaid)"


def test_rotate_hue_full_circle_returns_same_color():
    assert rotate_hue((200, 30, 40), 360) == (200, 30, 40)


def test_extract_colors_finds_main_color(tmp_path):
    # 75% red, 25% blue
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :75] = (200, 30, 40)
    img[:, 75:] = (30, 70, 170)
    path = tmp_path / "fabric.png"
    Image.fromarray(img).save(path)

    colors, percentages = extract_colors(path, n_colors=2)

    assert color_name(colors[0]) == "Red (Laal)"
    assert round(percentages[0]) == 75
