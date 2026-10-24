import torch

from mediscan.models.captioner import CustomMedicalCaptioner, Vocabulary, _banned_by_ngram, detokenize


def _vocab():
    v = Vocabulary(freq_threshold=1)
    v.build_vocabulary(["the heart size is normal .", "no pleural effusion , no pneumothorax ."])
    return v


def test_vocab_roundtrip_and_single_sos(tmp_path):
    v = _vocab()
    w = Vocabulary.load(v.save(tmp_path / "vocab.json"))
    assert w.itos == v.itos and w.stoi == v.stoi and len(w) == len(v)
    seq = w.numericalize("the heart")
    assert seq[0] == w.stoi["<SOS>"] and seq[1] != w.stoi["<SOS>"]  # один SOS (баг 8.3)


def test_ngram_blocking():
    assert _banned_by_ngram([5, 6, 7, 5, 6], 3) == {7}
    assert _banned_by_ngram([5, 6], 3) == set()


def test_detokenize():
    assert detokenize(["heart", "is", "normal", ".", "no", "effusion", "."]) == "Heart is normal.\nNo effusion."


def test_generate_greedy_beam_sampling():
    torch.manual_seed(0)
    v = _vocab()
    m = CustomMedicalCaptioner(16, 32, len(v), None, model_name="resnet18").eval()
    x = torch.randn(2, 3, 64, 64)
    g1 = m.generate(x, v, method="greedy", max_len=12)
    assert g1 == m.generate(x, v, method="greedy", max_len=12) and len(g1) == 2  # детерміновано
    b = m.generate(x[:1], v, method="beam", beam_size=3, max_len=12, sos_prefix=2)
    assert all(w not in ("<SOS>", "<PAD>", "<EOS>", "<UNK>") for w in b[0])
    s = m.generate(x[:1], v, method="sampling", max_len=12, generator=torch.Generator().manual_seed(1))
    assert isinstance(s[0], list)
