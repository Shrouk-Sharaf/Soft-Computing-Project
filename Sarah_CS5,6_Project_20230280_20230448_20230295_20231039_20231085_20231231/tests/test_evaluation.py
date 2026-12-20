import json
import numpy as np
import pytest

from src.nn.config import Config
from src.nn.metrics import (
    accuracy,
    confusion_matrix,
    f1_score,
    mae,
    precision,
    r2_score,
    recall,
    rmse,
)
from src.nn.network import Network


def test_binary_classification_metrics():
    y_true = np.array([[1], [0], [1], [0]])
    y_pred = np.array([[0.9], [0.8], [0.6], [0.1]])

    # TP=2, FP=1, FN=0, TN=1
    cm = confusion_matrix(y_pred, y_true)
    assert np.array_equal(cm, np.array([[1, 1], [0, 2]]))
    assert np.isclose(accuracy(y_pred, y_true), 0.75)
    assert np.isclose(precision(y_pred, y_true), 2.0 / 3.0)
    assert np.isclose(recall(y_pred, y_true), 1.0)
    assert np.isclose(f1_score(y_pred, y_true), 0.8)


def test_binary_metrics_zero_division_and_threshold():
    y_true = np.array([0, 1, 1])
    y_pred = np.array([0.2, 0.4, 0.45])

    assert precision(y_pred, y_true) == 0.0
    assert recall(y_pred, y_true) == 0.0
    assert f1_score(y_pred, y_true) == 0.0
    assert np.isclose(accuracy(y_pred, y_true, threshold=0.35), 1.0)


def test_multiclass_metrics_onehot_and_indices():
    y_pred = np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7],
        [0.6, 0.3, 0.1],
    ])
    y_true_onehot = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 0],
    ])
    y_true_idx = np.array([0, 1, 2, 1])

    for y_t in (y_true_onehot, y_true_idx):
        assert np.isclose(accuracy(y_pred, y_t), 0.75)
        # Class 0: prec=0.5, rec=1.0, f1=2/3; Class 1: prec=1.0, rec=0.5, f1=2/3; Class 2: 1.0
        assert np.isclose(precision(y_pred, y_t), (0.5 + 1.0 + 1.0) / 3.0)
        assert np.isclose(recall(y_pred, y_t), (1.0 + 0.5 + 1.0) / 3.0)
        assert np.isclose(f1_score(y_pred, y_t), (2.0 / 3.0 + 2.0 / 3.0 + 1.0) / 3.0)


def test_regression_metrics():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([[1.0], [3.0], [3.0], [5.0]])

    assert np.isclose(mae(y_pred, y_true), 0.5)
    assert np.isclose(rmse(y_pred, y_true), np.sqrt(0.5))
    assert np.isclose(r2_score(y_pred, y_true), 0.6)
    assert r2_score(np.array([2.0, 2.0]), np.array([2.0, 2.0])) == 1.0
    assert r2_score(np.array([1.0, 2.0]), np.array([2.0, 2.0])) == 0.0


def test_predict_1d_and_predict_classes():
    net = Network(seed=42)
    net.add_layer(2, 3, "relu")
    net.add_layer(3, 1, "sigmoid")

    single_pred = net.predict([0.5, -0.5])
    batch_pred = net.predict([[0.5, -0.5]])
    assert single_pred.shape == (1, 1)
    assert np.allclose(single_pred, batch_pred)

    cls = net.predict_classes([[0.0, 0.0], [1.0, 1.0]])
    assert cls.shape == (2,)
    assert set(cls.tolist()).issubset({0, 1})

    net_1d = Network(seed=0)
    net_1d.add_layer(1, 2, "linear")
    pred_1d = net_1d.predict([1.0, 2.0, 3.0])
    assert pred_1d.shape == (3, 2)


def test_evaluate_classification_and_regression():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y_1d = np.array([0, 1, 1, 0], dtype=float)

    net = Network(seed=0)
    net.add_layer(2, 4, "sigmoid")
    net.add_layer(4, 1, "sigmoid")
    net.train(X, y_1d, Config(learning_rate=0.5, epochs=3000, batch_size=4, seed=0), verbose=False)

    cls_res = net.evaluate(X, y_1d, loss="bce", classification=True)
    assert set(cls_res.keys()) == {"loss", "accuracy", "precision", "recall", "f1"}
    assert cls_res["loss"] < 0.2
    assert cls_res["accuracy"] == 1.0
    assert cls_res["f1"] == 1.0

    reg_res = net.evaluate(X, y_1d, loss="mse", metrics=["mae", "rmse", "r2"])
    assert set(reg_res.keys()) == {"loss", "mae", "rmse", "r2"}
    assert reg_res["r2"] > 0.9

    with pytest.raises(ValueError, match="Unknown metric"):
        net.evaluate(X, y_1d, metrics=["invalid_metric"])


def test_save_and_load_nested_and_validation(tmp_path):
    net = Network(seed=7)
    net.add_layer(3, 5, "relu")
    net.add_layer(5, 4, "tanh")
    net.add_layer(4, 2, "sigmoid")

    X = np.array([[1.0, -2.0, 0.5], [0.0, 1.0, -1.0]])
    model_path = tmp_path / "checkpoints" / "model.json"
    net.save(model_path)
    loaded = Network.load(model_path)

    assert len(loaded.layers) == 3
    assert [layer.act_name for layer in loaded.layers] == ["relu", "tanh", "sigmoid"]
    assert np.allclose(net.predict(X), loaded.predict(X))

    bad_ver_path = tmp_path / "bad_ver.json"
    bad_ver_path.write_text(json.dumps({"format_version": 99, "layers": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported model format version"):
        Network.load(bad_ver_path)

    bad_shape_path = tmp_path / "bad_shape.json"
    bad_shape_path.write_text(
        json.dumps({
            "format_version": 1,
            "layers": [{"n_in": 2, "n_out": 1, "activation": "linear", "W": [[1.0]], "b": [[0.0]]}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        Network.load(bad_shape_path)

