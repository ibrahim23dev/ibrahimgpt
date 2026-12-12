
from pathlib import Path

from tokenizers import Tokenizer, models
from tokenizers import trainers, pre_tokenizers
from tokenizers import normalizers, decoders


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"

OUTPUT_DIR = ROOT / "tokenizer"

OUTPUT_FILE = OUTPUT_DIR / "ibrahimgpt_bpe.json"


# Special tokens
SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]"
]


def train_tokenizer():

    print("=" * 50)
    print("       IBRAHIMGPT BPE TOKENIZER")
    print("=" * 50)

    # Find training files
    files = list(DATA_DIR.rglob("*.txt"))

    if not files:
        raise FileNotFoundError(
            "No training text files found!"
        )

    print("\nTraining files:")

    for file in files:
        print(file.name)

    # Initialize BPE model
    tokenizer = Tokenizer(
        models.BPE(unk_token="[UNK]")
    )

    # Text normalization
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.Lowercase()
    ])

    # Byte-level pre-tokenization
    tokenizer.pre_tokenizer = (
        pre_tokenizers.ByteLevel(
            add_prefix_space=False
        )
    )

    # Byte-level decoder
    tokenizer.decoder = decoders.ByteLevel()

    # Configure BPE trainer
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=(
            pre_tokenizers.ByteLevel.alphabet()
        ),
        show_progress=True
    )

    print("\nTraining BPE tokenizer...")

    # Train tokenizer
    tokenizer.train(
        [str(file) for file in files],
        trainer
    )

    # Save tokenizer
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer.save(str(OUTPUT_FILE))

    print("\nTokenizer saved!")
    print("Location:", OUTPUT_FILE)

    return tokenizer


def test_tokenizer(tokenizer):

    print("\n" + "=" * 50)
    print("       TOKENIZER TEST")
    print("=" * 50)

    sentence = (
        "IbrahimGPT is learning "
        "artificial intelligence."
    )

    encoded = tokenizer.encode(sentence)

    print("\nOriginal text:")
    print(sentence)

    print("\nTokens:")
    print(encoded.tokens)

    print("\nToken IDs:")
    print(encoded.ids)

    decoded = tokenizer.decode(encoded.ids)

    print("\nDecoded text:")
    print(decoded)

    print("\nVocabulary size:")
    print(tokenizer.get_vocab_size())

    print("\nBPE tokenizer test completed!")


if __name__ == "__main__":

    trained_tokenizer = train_tokenizer()

    test_tokenizer(trained_tokenizer)
