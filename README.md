# 🎨 Rang Saathi

**An AI color matcher for fabrics.** Upload a photo of a suit, kameez or any fabric. Rang Saathi finds its main colors with machine learning and suggests matching colors for a dupatta, lace or accessories.

*"Rang Saathi" means "color companion" in Urdu.*

![Rang Saathi result](docs/result.png)

## ✨ Features

- Finds the **5 main colors** in a fabric photo and how much of the fabric each one covers
- Names each color in **English and Urdu** (e.g. *Teal (Firozi)*, *Mustard (Sarson)*)
- Suggests **dupatta colors** using color-wheel theory: a bold contrast, two soft matches and one safe choice
- Runs in **Google Colab** with no installation

## 🧠 How it works

1. **Read the photo**: every pixel is a color made of Red, Green and Blue (RGB) values.
2. **K-Means clustering (the AI part)**: thousands of pixels are grouped into 5 clusters of similar colors. The center of each cluster is one "main color". Nobody tells the model which colors are in the fabric; it learns them from the pixels.
3. **Name the colors**: each main color is matched to the closest color in a list of named colors.
4. **Suggest matches** using the color wheel:
   | Suggestion | Rule |
   |---|---|
   | Bold contrast | The opposite color (180° on the wheel) |
   | Soft match | A neighbouring color (±30°) |
   | Always safe | Beige, which goes with almost everything |

## 🚀 Try it

### Option 1: Google Colab (easiest)

Open `notebooks/rang_saathi_colab.ipynb` in [Google Colab](https://colab.research.google.com), run the cells from top to bottom and upload your fabric photo.

### Option 2: On your computer

```bash
git clone https://github.com/<your-username>/rang-saathi.git
cd rang-saathi
pip install -r requirements.txt

python rang_saathi.py examples/sample_fabric.jpg
python rang_saathi.py my_suit.jpg --colors 7 --save docs/my_result.png
```

### Run the tests

```bash
pip install pytest
pytest
```

## 📁 Project structure

```
rang-saathi/
├── rang_saathi.py              # main code
├── requirements.txt            # Python libraries needed
├── notebooks/
│   └── rang_saathi_colab.ipynb # ready-to-run Colab notebook
├── examples/
│   └── sample_fabric.jpg       # test image
├── docs/
│   └── result.png              # example output
└── tests/
    └── test_rang_saathi.py     # automated tests
```

## 📸 Tips for good results

- Take the photo in **daylight**; yellow bulbs change colors.
- Keep **only the fabric** in the frame (no floor or hands).
- Prints with many colors work better with `--colors 7`.

## 🛣️ Ideas for the future

- [ ] A simple web app so it works from a phone
- [ ] Suggest matching **lace and button** colors
- [ ] Learn which combinations people actually like

## 🛠️ Built with

Python · scikit-learn (K-Means) · Pillow · NumPy · Matplotlib

## 📄 License

MIT
