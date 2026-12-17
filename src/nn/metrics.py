import numpy as np


def _to_class_labels(y_pred, y_true, threshold=0.5):
    """Convert raw predictions and targets into 1D integer class labels."""
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)

    if y_pred.ndim == 1 or y_pred.shape[1] == 1:
        pred_labels = (y_pred.ravel() >= threshold).astype(int)
        true_labels = y_true.ravel().astype(int)
        num_classes = 2
    else:
        pred_labels = y_pred.argmax(axis=1)
        if y_true.ndim == 1 or y_true.shape[1] == 1:
            true_labels = y_true.ravel().astype(int)
        else:
            true_labels = y_true.argmax(axis=1)
        num_classes = y_pred.shape[1]

    return pred_labels, true_labels, num_classes


def _align_regression(y_pred, y_true):
    """Align 1D and (n, 1) arrays for element-wise regression metrics."""
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    if y_pred.ndim == 2 and y_pred.shape[1] == 1 and y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    elif y_true.ndim == 2 and y_true.shape[1] == 1 and y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    return y_pred, y_true


def confusion_matrix(y_pred, y_true, threshold=0.5):
    """Compute confusion matrix with rows as true labels and columns as predictions."""
    pred_labels, true_labels, num_classes = _to_class_labels(y_pred, y_true, threshold)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (true_labels, pred_labels), 1)
    return cm


def _prf_scores(y_pred, y_true, threshold=0.5):
    """Compute precision, recall, and F1 (binary positive class or multi-class macro)."""
    y_pred_arr = np.asarray(y_pred)
    cm = confusion_matrix(y_pred_arr, y_true, threshold=threshold)

    if y_pred_arr.ndim == 1 or y_pred_arr.shape[1] == 1:
        tp = float(cm[1, 1])
        fp = float(cm[0, 1])
        fn = float(cm[1, 0])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    tp = np.diag(cm).astype(float)
    fp = np.sum(cm, axis=0).astype(float) - tp
    fn = np.sum(cm, axis=1).astype(float) - tp

    prec_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec_c = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    denom = prec_c + rec_c
    f1_c = np.divide(2.0 * prec_c * rec_c, denom, out=np.zeros_like(denom), where=denom > 0)

    return float(np.mean(prec_c)), float(np.mean(rec_c)), float(np.mean(f1_c))


def accuracy(y_pred, y_true, threshold=0.5):
    """Compute classification accuracy for binary or multi-class predictions."""
    pred_labels, true_labels, _ = _to_class_labels(y_pred, y_true, threshold)
    return float(np.mean(pred_labels == true_labels))


def precision(y_pred, y_true, threshold=0.5):
    """Compute precision (positive class for binary, macro-average for multi-class)."""
    return _prf_scores(y_pred, y_true, threshold=threshold)[0]


def recall(y_pred, y_true, threshold=0.5):
    """Compute recall (positive class for binary, macro-average for multi-class)."""
    return _prf_scores(y_pred, y_true, threshold=threshold)[1]


def f1_score(y_pred, y_true, threshold=0.5):
    """Compute F1 score (positive class for binary, macro-average for multi-class)."""
    return _prf_scores(y_pred, y_true, threshold=threshold)[2]


def mae(y_pred, y_true):
    """Compute Mean Absolute Error."""
    y_pred, y_true = _align_regression(y_pred, y_true)
    return float(np.mean(np.abs(y_pred - y_true)))


def rmse(y_pred, y_true):
    """Compute Root Mean Squared Error."""
    y_pred, y_true = _align_regression(y_pred, y_true)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def r2_score(y_pred, y_true):
    """Compute coefficient of determination (R^2)."""
    y_pred, y_true = _align_regression(y_pred, y_true)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1.0 - ss_res / ss_tot)


CLASSIFICATION_METRICS = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1_score,
}

REGRESSION_METRICS = {
    "mae": mae,
    "rmse": rmse,
    "r2": r2_score,
}

METRICS = {**CLASSIFICATION_METRICS, **REGRESSION_METRICS}
