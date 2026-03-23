from unittest.mock import MagicMock
from model_callbacks import my_callbacks, accuracy_threshold

def test_on_epoch_end_accuracy_below_threshold():
    callback = my_callbacks()
    callback.model = MagicMock()
    callback.model.stop_training = False

    # Accuracy is 0.97, threshold is 0.98
    callback.on_epoch_end(0, logs={'accuracy': 0.97})

    assert callback.model.stop_training is False

def test_on_epoch_end_accuracy_at_threshold():
    callback = my_callbacks()
    callback.model = MagicMock()
    callback.model.stop_training = False

    # Accuracy is 0.98, threshold is 0.98
    callback.on_epoch_end(0, logs={'accuracy': 0.98})

    assert callback.model.stop_training is True

def test_on_epoch_end_accuracy_above_threshold():
    callback = my_callbacks()
    callback.model = MagicMock()
    callback.model.stop_training = False

    # Accuracy is 0.99, threshold is 0.98
    callback.on_epoch_end(0, logs={'accuracy': 0.99})

    assert callback.model.stop_training is True

def test_on_epoch_end_no_accuracy_in_logs():
    callback = my_callbacks()
    callback.model = MagicMock()
    callback.model.stop_training = False

    # No 'accuracy' key in logs
    callback.on_epoch_end(0, logs={})

    assert callback.model.stop_training is False

def test_on_epoch_end_none_logs():
    callback = my_callbacks()
    callback.model = MagicMock()
    callback.model.stop_training = False

    # logs is None
    callback.on_epoch_end(0, logs=None)

    assert callback.model.stop_training is False
