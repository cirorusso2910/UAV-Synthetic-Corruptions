COLOR_GT_BGR = (0, 255, 0)  # green (GT box itself, regardless of match)
COLOR_IGNORE_BGR = (0, 0, 255)  # red

# per-detection category color, from the same greedy assignment the evaluation uses
DET_CATEGORY_COLOR_BGR = {
    "true_positive": (255, 0, 0),  # blue
    "localization_error": (0, 165, 255),  # orange
    "background_fp": (255, 0, 255),  # magenta
    "duplicate": (128, 128, 128),  # gray -- would-be TP, but its GT was already claimed
}
DET_CATEGORY_LABEL = {
    "true_positive": "TP",
    "localization_error": "LOC",
    "background_fp": "BG_FP",
    "duplicate": "DUP",
}
