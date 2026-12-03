"""
Rang Saathi: an AI color matcher for fabrics.

Give it a photo of a fabric (a suit, kameez or any cloth). It finds the main
colors with K-Means clustering and suggests matching colors for a dupatta,
lace or accessories using color-wheel theory.

Usage:
    python rang_saathi.py examples/sample_fabric.jpg
    python rang_saathi.py my_suit.jpg --colors 7 --save docs/result.png
"""
import argparse
import colorsys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

# Named colors (English + Urdu name) and their RGB values.
COLOR_NAMES = {
    "Red (Laal)": (200, 30, 40),
    "Maroon": (110, 20, 35),
    "Plum (Aloo Bukhara)": (125, 25, 85),
    "Pink (Gulabi)": (235, 120, 170),
    "Orange (Narangi)": (240, 130, 30),
    "Yellow (Peela)": (245, 215, 50),
    "Mustard (Sarson)": (200, 160, 30),
    "Green (Hara)": (40, 140, 60),
    "Olive (Mehndi)": (110, 120, 40),
    "Teal (Firozi)": (30, 160, 160),
    "Sky Blue (Asmani)": (130, 190, 235),
    "Blue (Neela)": (30, 70, 170),
    "Purple (Jamni)": (110, 50, 140),
    "Brown (Bhoora)": (120, 75, 40),
    "Beige (Badami)": (220, 195, 160),
    "Grey (Surmai)": (128, 128, 128),
    "Black (Kaala)": (20, 20, 20),
    "White (Safaid)": (245, 245, 245),
}


def color_name(rgb):
    """Return the name of the closest known color."""
    rgb = np.array(rgb)
    return min(COLOR_NAMES, key=lambda n: np.sum((np.array(COLOR_NAMES[n]) - rgb) ** 2))


def extract_colors(image_path, n_colors=5):
    """Find the main colors in an image using K-Means clustering.

    Returns (colors, percentages), sorted from most to least common.
    """
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((200, 200))                      # smaller image = faster
    pixels = np.array(img).reshape(-1, 3)          # each pixel is (R, G, B)

    model = KMeans(n_clusters=n_colors, n_init=10, random_state=0)
    labels = model.fit_predict(pixels)             # the machine learning step

    counts = np.bincount(labels, minlength=n_colors)
    order = np.argsort(-counts)
    colors = model.cluster_centers_[order].astype(int)
    percentages = counts[order] / counts.sum() * 100
    return colors, percentages


def rotate_hue(rgb, degrees):
    """Move a color around the color wheel by the given number of degrees."""
    r, g, b = [x / 255 for x in rgb]
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    h = (h + degrees / 360) % 1.0
    return tuple(int(round(x * 255)) for x in colorsys.hls_to_rgb(h, l, s))


def suggest_matches(main_color):
    """Suggest dupatta colors using basic color theory."""
    return {
        "Bold contrast": rotate_hue(main_color, 180),   # complementary
        "Soft match": rotate_hue(main_color, 30),       # analogous
        "Soft match 2": rotate_hue(main_color, -30),    # analogous
        "Always safe": COLOR_NAMES["Beige (Badami)"],
    }


def plot_result(image_path, colors, percentages, matches, save_path=None):
    """Show the fabric, its main colors and the suggested matches side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5),
                             gridspec_kw={"width_ratios": [1.2, 1, 1]})

    axes[0].imshow(Image.open(image_path))
    axes[0].set_title("Your fabric")
    axes[0].axis("off")

    labels = [f"{color_name(c)}  {p:.0f}%" for c, p in zip(colors, percentages)]
    axes[1].barh(labels[::-1], percentages[::-1], color=colors[::-1] / 255, edgecolor="black")
    axes[1].set_title("Colors found by AI")

    match_labels = [f"{k}\n{color_name(v)}" for k, v in matches.items()]
    match_colors = np.array(list(matches.values())) / 255
    axes[2].barh(match_labels[::-1], [1] * len(match_colors),
                 color=match_colors[::-1], edgecolor="black")
    axes[2].set_xticks([])
    axes[2].set_title("Suggested dupatta colors")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
        print(f"Saved result to {save_path}")
    else:
        plt.show()


def rang_saathi(image_path, n_colors=5, save_path=None):
    """Run the full pipeline on one image."""
    colors, percentages = extract_colors(image_path, n_colors)
    main = colors[0]
    matches = suggest_matches(main)

    print(f"Main fabric color: {color_name(main)}")
    for label, rgb in matches.items():
        print(f"  {label}: {color_name(rgb)}")

    plot_result(image_path, colors, percentages, matches, save_path)
    return colors, percentages, matches


def main():
    parser = argparse.ArgumentParser(description="Find fabric colors and suggest dupatta matches.")
    parser.add_argument("image", help="path to a fabric photo")
    parser.add_argument("--colors", type=int, default=5, help="how many colors to find (default 5)")
    parser.add_argument("--save", help="save the result image instead of showing it")
    args = parser.parse_args()
    rang_saathi(args.image, args.colors, args.save)


if __name__ == "__main__":
    main()
