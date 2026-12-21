import numpy as np
import torch
from transformers import BertConfig, BertModel

from sight_reader import encoder


def tiny():
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64)
    return BertModel(cfg, add_pooling_layer=False)


NOTES = [[2, 5, 9, 3], [2, 7, 3], [2, 11, 12, 13, 14, 3]]


def test_answers_do_not_depend_on_who_shares_the_batch():
    model = encoder.FastReader(tiny(), [4, 3])
    together = encoder.predict_logits(model, NOTES)
    alone = [encoder.predict_logits(model, [n]) for n in NOTES]
    for j, width in enumerate((4, 3)):
        assert together[j].shape == (3, width)
        assert np.allclose(together[j], np.vstack([a[j] for a in alone]), atol=0.03)


def test_vectors_have_length_one_and_keep_order():
    v = encoder.embed(tiny(), NOTES)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert np.allclose(v[1], encoder.embed(tiny(), [NOTES[1]])[0], atol=0.03)


def test_every_note_is_trained_on_once_per_pass():
    lengths = np.random.default_rng(0).integers(5, 60, 1000)
    batches = encoder.bucketed_batches(lengths, 64, np.random.default_rng(1))
    assert sorted(np.concatenate(batches)) == list(range(1000))
    spread = np.mean([lengths[b].max() - lengths[b].min() for b in batches])
    assert spread < 15
