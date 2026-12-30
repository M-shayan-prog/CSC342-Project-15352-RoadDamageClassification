"""Settings and image preprocessing shared by data preparation, training and the app."""
from PIL import Image

IMG_SIZE = 160
SEED = 42

# RDD2022 damage codes, in the order of the model's output neurons.
CLASS_CODES = ["D00", "D10", "D20", "D40"]
CLASS_NAMES = ["Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole"]

# Extra road kept around each annotated box, as a fraction of its longer side.
CONTEXT = 0.15


def square_region(xmin, ymin, xmax, ymax, width, height, context=CONTEXT):
    """Return a square region centred on a box and kept inside the image.

    A square keeps the true shape and direction of the damage. Stretching a long
    thin box to a square would hide the difference between D00 and D10 cracks.
    """
    side = max(xmax - xmin, ymax - ymin) * (1 + 2 * context)
    side = int(round(min(side, width, height)))
    left = int(round((xmin + xmax) / 2 - side / 2))
    top = int(round((ymin + ymax) / 2 - side / 2))
    left = min(max(left, 0), width - side)
    top = min(max(top, 0), height - side)
    return left, top, left + side, top + side


def crop_and_resize(image, region):
    """Crop a region and resize it to the model's input size (RGB, 0-255)."""
    return image.convert("RGB").crop(region).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
