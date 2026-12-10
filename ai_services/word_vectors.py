"""Read-only stand-in for gensim's Word2Vec, so the services run without gensim.

models/word2vec_vectors.npz holds the vectors of the team's models/word2vec.model, exported once
with gensim 4.4 (same 13,690 words, same 100-d float32 vectors). Only what the services use is here:
model.wv[word], word in model.wv, model.vector_size.
"""
from pathlib import Path

import numpy as np


class _Vectors:
    def __init__(self, keys, vectors):
        self.key_to_index = {k: i for i, k in enumerate(keys)}
        self.vectors = vectors

    def __contains__(self, word):
        return word in self.key_to_index

    def __getitem__(self, word):
        return self.vectors[self.key_to_index[word]]


class Word2Vec:
    def __init__(self, keys, vectors):
        self.wv = _Vectors(keys, vectors)
        self.vector_size = vectors.shape[1]

    @classmethod
    def load(cls, path):
        data = np.load(Path(path).with_name("word2vec_vectors.npz"))
        return cls(data["keys"].tolist(), data["vectors"])
