from pathlib import Path
import sentencepiece as spm


class AppleSeedTokenizer:
    def __init__(self, model_path):
        self.processor = spm.SentencePieceProcessor(model_file=str(model_path))

    @property
    def vocab_size(self):
        return self.processor.get_piece_size()

    @property
    def bos_id(self):
        return self.processor.bos_id()

    @property
    def eos_id(self):
        return self.processor.eos_id()

    def encode(self, text, add_bos=False, add_eos=False):
        ids = self.processor.encode(text, out_type=int)
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        return self.processor.decode([int(token_id) for token_id in ids])

    @classmethod
    def train(cls, input_path, model_prefix, vocab_size=4000):
        input_path = Path(input_path)
        model_prefix = Path(model_prefix)
        model_prefix.parent.mkdir(parents=True, exist_ok=True)
        spm.SentencePieceTrainer.train(
            input=str(input_path),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=0.9995,
            input_sentence_size=1000000,
            shuffle_input_sentence=True,
            normalization_rule_name="nfkc",
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            hard_vocab_limit=False,
        )
        return cls(model_prefix.with_suffix(".model"))
