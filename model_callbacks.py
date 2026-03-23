# callbacks
accuracy_threshold = 98e-2

class my_callbacks:
    """
    A simplified version of tf.keras.callbacks.Callback for testing purposes.
    In a real environment, this should inherit from tf.keras.callbacks.Callback.
    """
    def __init__(self):
        self.model = None

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        accuracy = logs.get('accuracy')
        if accuracy is not None and accuracy >= accuracy_threshold:
            print('\nFor Epoch', epoch, '\nAccuracy has reach = %2.2f%%' %(accuracy*100), 'training has been stopped.')
            if self.model is not None:
                self.model.stop_training = True
