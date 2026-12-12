
from pathlib import Path

from basic_tokenizer import IbrahimTokenizer


# Load dataset
dataset_path = Path("data/raw/sample.txt")

with open(dataset_path, "r", encoding="utf-8") as file:
    texts = file.readlines()


# Initialize tokenizer
tokenizer = IbrahimTokenizer()

# Build vocabulary
tokenizer.build_vocab(texts)


# Test sentence
sentence = "IbrahimGPT is learning artificial intelligence."

tokens = tokenizer.tokenize(sentence)

encoded = tokenizer.encode(sentence)

decoded = tokenizer.decode(encoded)


print("=" * 45)
print("       IBRAHIMGPT TOKENIZER")
print("=" * 45)

print("\nOriginal Text:")
print(sentence)

print("\nTokens:")
print(tokens)

print("\nEncoded IDs:")
print(encoded)

print("\nDecoded Text:")
print(decoded)

print("\nVocabulary Size:")
print(tokenizer.get_vocab_size())

print("\nVocabulary:")
print(tokenizer.vocab)
