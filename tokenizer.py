from tasks import make_splits
from student_info import STUDENT_ID

TASK = int(STUDENT_ID[-1])

sp = make_splits(TASK)

characters = set()

for split in ["train", "test_in", "test_long"]:
    for source, target in sp[split]:
        characters.update(source)
        characters.update(target)

special_tokens = ["<pad>", "<bos>", "<sep>", "<eos>"]

vocab = special_tokens + sorted(characters)

stoi = {ch: i for i, ch in enumerate(vocab)} #string to integer
itos = {i: ch for i, ch in enumerate(vocab)} #integer to string

PAD_ID = stoi["<pad>"]
BOS_ID = stoi["<bos>"]
SEP_ID = stoi["<sep>"]
EOS_ID = stoi["<eos>"]

VOCAB_SIZE = len(vocab)

def encode(text):
    return [stoi[ch] for ch in text]

def decode(token_ids):
    # Your code here
    return "".join([itos[i] for i in token_ids])

if __name__ == "__main__":

    print("=" * 50)
    print(f"Student ID: {STUDENT_ID}")
    print("=" * 50)

    print(f"Unique characters: {len(characters)}")
    print(f"Special tokens: {len(special_tokens)}")
    print(f"Vocabulary size: {VOCAB_SIZE}")

    print("\nVocabulary:")
    print(vocab)

    print("\nSpecial Token IDs:")
    print(f"PAD: {PAD_ID}")
    print(f"BOS: {BOS_ID}")
    print(f"SEP: {SEP_ID}")
    print(f"EOS: {EOS_ID}")

    # Test encoding and decoding
    text = "sixth of may 1928"

    encoded = encode(text)
    decoded = decode(encoded)

    print("\n--- Tokenizer Test ---")
    print(f"Original: {text}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")

    # Verify reconstruction
    assert text == decoded, "Tokenizer failed!"

    print("\nTokenizer test passed!")