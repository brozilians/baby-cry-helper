"""Canonical labels for the app, and how each dataset's folder names map onto them.

The app uses the 5 Dunstan Baby Language categories:
    hungry      "Neh"
    sleepy      "Owh"
    discomfort  "Heh"   (diaper, too hot/cold)
    gas         "Eairh" (lower wind / belly pain)
    burp        "Eh"
"""

LABELS = ["hungry", "sleepy", "discomfort", "gas", "burp"]

# folder name (lower case) -> canonical label
FOLDER_TO_LABEL = {
    # Donate-a-Cry corpus
    "hungry": "hungry",
    "tired": "sleepy",
    "discomfort": "discomfort",
    "belly_pain": "gas",
    "burping": "burp",
    # InfantCry-DBL (Dunstan sound names)
    "neh": "hungry",
    "owh": "sleepy",
    "heh": "discomfort",
    "eairh": "gas",
    "eh": "burp",
}
