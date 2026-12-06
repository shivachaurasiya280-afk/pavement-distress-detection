"""Class definitions shared by every script.

RDD2022 uses codes like D00/D10/D20/D40. We map them to readable names.
Labels not listed in LABEL_MAP (e.g. D43, D44, D50, Block crack) are skipped.
"""

# YOLO class id -> name (order matters, this is what the model learns)
CLASS_NAMES = [
    "longitudinal_crack",  # 0  (RDD code D00)
    "transverse_crack",    # 1  (D10)
    "alligator_crack",     # 2  (D20)
    "pothole",             # 3  (D40)
    "patch",               # 4  ("Repair" in some RDD2022 countries)
]

# Raw label in the XML annotation -> YOLO class id
LABEL_MAP = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3,
    "Repair": 4,
    "repair": 4,
}

# Rough severity weight per class, used to give each image a simple score
SEVERITY_WEIGHT = {
    "longitudinal_crack": 1.0,
    "transverse_crack": 1.0,
    "alligator_crack": 2.0,
    "pothole": 3.0,
    "patch": 0.5,
}

# Box colours (BGR) for drawing
COLORS = {
    "longitudinal_crack": (0, 200, 255),
    "transverse_crack": (0, 140, 255),
    "alligator_crack": (0, 0, 255),
    "pothole": (180, 0, 180),
    "patch": (200, 160, 0),
}
