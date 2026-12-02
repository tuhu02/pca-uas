import numpy as np


def evaluate(actual, predicted):

    correct = actual == predicted

    benar = np.sum(correct)
    salah = len(actual) - benar
    accuracy = benar / len(actual) * 100

    return correct, benar, salah, accuracy