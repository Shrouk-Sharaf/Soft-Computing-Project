## Project Report

- [Project Report (Google Docs)](https://docs.google.com/document/d/10ybBx5qWm6uAtHZaLROayh3RgK_JvGGjmVrT2hUOHf4/edit?usp=sharing)

## Project Structure

- `src/nn/config.py`: `Config` dataclass for training hyperparameters (`learning_rate`, `epochs`, `batch_size`, `loss`, `shuffle`, `seed`).
- `src/nn/activations.py`: `sigmoid`, `relu`, `tanh`, `linear` activations and derivatives.
- `src/nn/loss.py`: `mse` and `bce` loss functions and gradients.
- `src/nn/layer.py`: `Layer` class (`forward`, `backward`, `update`).
- `src/nn/metrics.py`: Classification (`accuracy`, `precision`, `recall`, `f1_score`, `confusion_matrix`) and regression (`mae`, `rmse`, `r2_score`) metrics.
- `src/nn/network.py`: `Network` class (`add_layer`, `train`, `predict`, `predict_classes`, `evaluate`, `save`, `load`).
- `tests/`: Unit tests (`test_layer.py`, `test_network.py`, `test_evaluation.py`).

## Setup & Tests

```bash
pip install -r requirements.txt
python -m pytest -v
```

