"""
Character Tokenizer
====================
28 tokens: A-Z + space + CTC blank (▁).
Identical to original — tokenization is independent of quantization.
"""

from tokenizers import Tokenizer, models, pre_tokenizers, decoders


def get_tokenizer(save_path="tokenizer.json"):
    tokenizer = Tokenizer(models.BPE())

    # Blank/pad token for CTC
    tokenizer.add_special_tokens(["▁"])

    # Character-level tokens: A-Z and space
    tokenizer.add_tokens(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ "))

    # Byte-level pre-tokenizer and decoder
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()

    tokenizer.blank_token = "▁"
    tokenizer.blank_token_id = tokenizer.token_to_id("▁")

    tokenizer.save(save_path)
    return tokenizer


if __name__ == "__main__":
    tokenizer = get_tokenizer()
    print("OneBit STT Tokenizer created.")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")
    print(f"Blank token id: {tokenizer.token_to_id('▁')}")

    encoded = tokenizer.encode("HELLO WORLD")
    print(f"Encoded 'HELLO WORLD': {encoded.ids}")
    print(f"Decoded: {tokenizer.decode(encoded.ids)}")
