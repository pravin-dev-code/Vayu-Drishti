import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "datasets/insat_dataset/raw/metadata.csv"

IMAGE_DIR = ROOT / "datasets/insat_dataset/raw/Cropped_cyclone_images"

OUTPUT_DIR = ROOT / "reports"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(CSV_PATH)

df["Category"] = df["Category"].str.upper().str.strip()
df["Set"] = df["Set"].str.lower().str.strip()

df["Sequence"] = pd.to_numeric(
    df["Sequence"], errors="coerce"
)

# Select sequence 9 validation images
sequence_df = df[
    (df["Set"] == "validation") &
    (df["Sequence"] == 9)
]

# Select training images of the same categories
train_df = df[
    (df["Set"] == "train") &
    (df["Category"].isin(["D", "DD", "CS"]))
]

samples = []

for category in ["D", "DD", "CS"]:

    # Four images from sequence 9
    validation_samples = sequence_df[
        sequence_df["Category"] == category
    ].head(4)

    # Four training images of the same category
    training_samples = train_df[
        train_df["Category"] == category
    ].sample(
        n=4,
        random_state=42
    )

    for _, row in validation_samples.iterrows():
        samples.append(("Sequence 9", row))

    for _, row in training_samples.iterrows():
        samples.append(("Training", row))


# Create contact sheet
tile_width = 300
tile_height = 260

columns = 4
rows = (len(samples) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * tile_width, rows * tile_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, (source, row) in enumerate(samples):

    image_path = IMAGE_DIR / str(row["filename"])

    image = Image.open(image_path).convert("RGB")
    image.thumbnail((280, 205))

    x = (index % columns) * tile_width
    y = (index // columns) * tile_height

    sheet.paste(image, (x + 10, y + 35))

    label = (
        f"{source} | {row['Category']}\n"
        f"{row['filename']}"
    )

    draw.text(
        (x + 10, y + 5),
        label,
        fill="black"
    )


output_path = OUTPUT_DIR / "sequence_visual_comparison.jpg"

sheet.save(output_path)

print("Images compared:", len(samples))
print("Saved:", output_path)
print("Visual comparison completed!")