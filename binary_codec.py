def text_to_binary(text: str) -> str:
    return " ".join(f"{b:08b}" for b in text.encode("ascii"))


def binary_to_text(bits: str) -> str:
    return bytes(int(g, 2) for g in bits.split()).decode("ascii")
