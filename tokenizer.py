import json
from pathlib import Path


class CharacterTokenizer:
    PAD = "<pad>"
    UNK = "<unk>"
    BOS = "<bos>"
    EOS = "<eos>"

    SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]

    def __init__(self, vocab):
        self.vocab = list(vocab)
        self.stoi = {token: index for index, token in enumerate(self.vocab)}
        self.itos = {index: token for index, token in enumerate(self.vocab)}

        for token in self.SPECIAL_TOKENS:
            if token not in self.stoi:
                raise ValueError(f"Special token is missing: {token}")

    @classmethod
    def from_text(cls, text):
        characters = sorted(set(text))
        return cls(cls.SPECIAL_TOKENS + characters)

    @property
    def vocab_size(self):
        return len(self.vocab)

    @property
    def pad_id(self):
        return self.stoi[self.PAD]

    @property
    def unk_id(self):
        return self.stoi[self.UNK]

    @property
    def bos_id(self):
        return self.stoi[self.BOS]

    @property
    def eos_id(self):
        return self.stoi[self.EOS]

    def encode(self, text, add_bos=False, add_eos=False):
        token_ids = [self.stoi.get(char, self.unk_id) for char in text]

        if add_bos:
            token_ids.insert(0, self.bos_id)
        if add_eos:
            token_ids.append(self.eos_id)

        return token_ids

    def decode(self, token_ids, skip_special_tokens=True):
        output = []
        special = set(self.SPECIAL_TOKENS)

        for token_id in token_ids:
            token = self.itos.get(int(token_id), self.UNK)
            if skip_special_tokens and token in special:
                continue
            output.append(token)

        return "".join(output)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump({"vocab": self.vocab}, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        return cls(payload["vocab"])
