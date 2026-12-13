import re

# Source "fingerprints" that reveal the website, not whether the news is true
CLEANING_PATTERNS = [
    r"^.{0,120}?\(reuters\)\s*[-–—]?\s*",                 # "WASHINGTON (Reuters) -" at the start
    r"\breuters\b",                                        # any other mention of Reuters
    r"featured\s+image\s*[:\-]?\s*(\S+\s*){0,4}",          # "Featured Image: Mark Wilson/Getty Images"
    r"(image|photo|screenshot)\s*(:|via|by|credit)\s*(\S+\s+){0,3}",  # "Image via ...", "Photo by ..."
    r"https?://\S+",                                       # web links
    r"pic\.twitter\.com/\S+",                              # embedded tweet images
    r"www\.\S+",                                           # web addresses
    r"21st century wire",                                  # a source name
]

COMPILED = [re.compile(p, flags=re.IGNORECASE) for p in CLEANING_PATTERNS]


def clean_text(text):
    """Remove source fingerprints from one string."""
    for pattern in COMPILED:
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()