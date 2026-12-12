
import re
from collections import Counter


class IbrahimTokenizer:

    def __init__(self):
        self.vocab = {}
        self.inverse_vocab = {}

        self.special_tokens = [
            "<PAD>",
            "<UNK>",
            "<BOS>",
            "<EOS>"
        ]

    # 1. Split text into tokens
    def tokenize(self, text):

        text = text.lower()

        tokens = re.findall(
            r"\w+|[^\w\s]",
            text
        )

        return tokens

    # 2. Build vocabulary
    def build_vocab(self, texts):

        counter = Counter()

        for text in texts:
            tokens = self.tokenize(text)
            counter.update(tokens)

        self.vocab = {
            token: index
            for index, token in enumerate(
                self.special_tokens
            )
        }

        for token, _ in counter.most_common():

            if token not in self.vocab:

                self.vocab[token] = len(
                    self.vocab
                )

        self.inverse_vocab = {
            index: token
            for token, index in self.vocab.items()
        }

    # 3. Encode text into IDs
    def encode(self, text):

        tokens = self.tokenize(text)

        return [
            self.vocab.get(
                token,
                self.vocab["<UNK>"]
            )
            for token in tokens
        ]

    # 4. Decode IDs into text
    def decode(self, token_ids):

        tokens = [
            self.inverse_vocab.get(
                token_id,
                "<UNK>"
            )
            for token_id in token_ids
        ]

        return " ".join(tokens)

    # 5. Show vocabulary
    def get_vocab_size(self):

        return len(self.vocab)
