import collections
import math
import pickle


class BigramLM:
    # interpolated absolute-discounting word bigram model
    def __init__(self, lines, d=0.75):
        self.uni = collections.Counter()
        self.bi = collections.Counter()
        self.follow = collections.Counter()
        for text in lines:
            words = ["<s>"] + text.split() + ["</s>"]
            self.uni.update(words)
            self.bi.update(zip(words, words[1:]))
        for a, _ in self.bi:
            self.follow[a] += 1
        self.N = sum(self.uni.values())
        self.V = len(self.uni) + 1
        self.d = d

    def logprob(self, sent):
        words = ["<s>"] + sent.split() + ["</s>"]
        total = 0.0
        for a, b in zip(words, words[1:]):
            pu = (self.uni.get(b, 0) + 0.1) / (self.N + 0.1 * self.V)
            ca = self.uni.get(a, 0)
            if ca:
                lam = self.d * self.follow.get(a, 0) / ca
                p = max(self.bi.get((a, b), 0) - self.d, 0) / ca + lam * pu
            else:
                p = pu
            total += math.log(p)
        return total / (len(words) - 1)


class _LMUnpickler(pickle.Unpickler):
    # allow loading pickles saved from other module names
    def find_class(self, module, name):
        if name == "BigramLM":
            return BigramLM
        return super().find_class(module, name)


def load_lm(path):
    with open(path, "rb") as f:
        return _LMUnpickler(f).load()
