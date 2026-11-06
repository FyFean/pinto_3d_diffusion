"""Small checkpointed state for epoch-boundary training recovery."""
import os

import tensorflow as tf


class TrainingProgress(tf.Module):
    def __init__(self):
        super().__init__()
        self.epoch = tf.Variable(0, trainable=False, dtype=tf.int64)
        self.best_val = tf.Variable(float('inf'), trainable=False, dtype=tf.float64)
        self.epochs_no_improve = tf.Variable(0, trainable=False, dtype=tf.int64)
        self.best_checkpoint = tf.Variable('', trainable=False, dtype=tf.string)

    def record_epoch(self, epoch, val_loss, min_delta, best_manager):
        """Update progress before saving, including the best checkpoint's own path."""
        self.epoch.assign(epoch)
        improved = val_loss < float(self.best_val.numpy()) - min_delta
        if improved:
            self.best_val.assign(val_loss)
            self.epochs_no_improve.assign(0)
            # Explicit numbering lets the checkpoint include its own path.
            path = os.path.abspath(os.path.join(best_manager.directory, f'ckpt-{epoch}'))
            self.best_checkpoint.assign(path)
            best_manager.save(checkpoint_number=epoch)
        else:
            self.epochs_no_improve.assign_add(1)
        return improved

    def best_path(self):
        path = self.best_checkpoint.numpy().decode('utf-8')
        if path and not tf.io.gfile.exists(path + '.index'):
            raise FileNotFoundError(f'Protected best checkpoint is missing: {path}')
        return path or None


def validate_resume_checkpoint(path):
    """Reject older checkpoints that cannot recover the complete training state."""
    keys = {name for name, _ in tf.train.list_variables(path)}
    required = {
        f'progress/{name}/.ATTRIBUTES/VARIABLE_VALUE'
        for name in ('epoch', 'best_val', 'epochs_no_improve', 'best_checkpoint')
    }
    if not required.issubset(keys):
        raise ValueError('Checkpoint lacks training progress; start a fresh run instead of silently resetting patience or best loss.')
    if len([name for name in keys if '/projection/' in name]) != 2:
        raise ValueError('Checkpoint lacks both tracked Fourier matrices; start a fresh run.')
