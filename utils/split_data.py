import numpy as np


def split_dataset(labels, ratio, seed=42):

    rng = np.random.default_rng(seed)

    train = []
    test = []

    for label in np.unique(labels):

        indices = np.where(labels == label)[0]
        indices = rng.permutation(indices)

        n = len(indices)
        k = int(n * ratio)

        train.extend(indices[:k])
        test.extend(indices[k:])

    return np.array(train), np.array(test)