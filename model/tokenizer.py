
import json


class RoleplayTokenizer:
    PAD = 0
    BOS = 1
    EOS = 2

    BYTE_OFFSET = 3
    VOCAB_SIZE = 259

    def encode(self, text, add_special_tokens=True):
        data = list(text.encode("utf-8"))
        tokens = [byte + self.BYTE_OFFSET for byte in data]

        if add_special_tokens:
            return [self.BOS] + tokens + [self.EOS]

        return tokens

    def decode(self, tokens, skip_special_tokens=True):
        data = bytearray()

        for token in tokens:
            if token in (self.PAD, self.BOS, self.EOS):
                if skip_special_tokens:
                    continue

            if self.BYTE_OFFSET <= token < self.VOCAB_SIZE:
                data.append(token - self.BYTE_OFFSET)

        return data.decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as file:
            json.dump({
                "type": "roleplay-byte-tokenizer",
                "version": 1,
                "vocab_size": self.VOCAB_SIZE
            }, file, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if data.get("type") != "roleplay-byte-tokenizer":
            raise ValueError("Invalid tokenizer file.")

        return cls()
