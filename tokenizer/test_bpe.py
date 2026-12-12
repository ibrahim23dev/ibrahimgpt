
from pathlib import Path
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = (
    ROOT / "tokenizer" / "ibrahimgpt_bpe.json"
)


# Load trained tokenizer
tokenizer = Tokenizer.from_file(
    str(TOKENIZER_PATH)
)


# Test sentences
sentences = [
    "IbrahimGPT is my own language model.",
    "Artificial intelligence is fascinating.",
    "Transformers learn patterns from data.",
    "I want to build my own AI model."
]


for sentence in sentences:

    encoded = tokenizer.encode(sentence)

    decoded = tokenizer.decode(encoded.ids)

    print("\nOriginal:", sentence)

    print("Tokens:", encoded.tokens)

    print("IDs:", encoded.ids)

    print("Decoded:", decoded)


print("\nVocabulary size:", tokenizer.get_vocab_size())
