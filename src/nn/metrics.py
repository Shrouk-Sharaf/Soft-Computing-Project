import numpy as np

def accuracy(y_pred, y_true):
    if y_pred.shape[1] == 1:
        predicted = (y_pred >= 0.5).astype(int)
        actual = y_true.astype(int)
    else:
        predicted = y_pred.argmax(axis=1)
        actual = y_true.argmax(axis=1)
    return float(np.mean(predicted == actual))