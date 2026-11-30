import regex


_ROMANIZED_HINDI_MARKERS = {
    "hai", "hain", "mein", "hote", "hoti", "hota", "nahi", "nahin", "tha", "thi",
    "kya", "kaun", "kitna", "kitne", "kitni", "pehli", "gaya", "gayi", "baje",
}


def is_romanized_hindi(text):
    return len(set(tokenize(text)) & _ROMANIZED_HINDI_MARKERS) >= 2


def tokenize(text):
    return regex.findall(
        r"[\p{L}\p{M}\p{N}]+",
        text.lower()
    )
