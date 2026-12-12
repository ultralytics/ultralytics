# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

try:
    from ray import tune

    assert hasattr(tune, "get_context")  # verify Ray>=2.41 Tune API, also required by tuner.run_ray_tune
except (ImportError, AssertionError):
    tune = None


def on_fit_epoch_end(trainer):
    """Report training metrics to Ray Tune at epoch end when a Ray session is active.

    Sends the trainer's metrics and epoch number to Ray Tune in an active Ray Tune session, except on the last epoch,
    whose final-validation metrics the trainable returns so the scheduler cannot stop the trial before them.

    Args:
        trainer (ultralytics.engine.trainer.BaseTrainer): The Ultralytics trainer object containing metrics and epochs.

    Examples:
        >>> # Called automatically by the Ultralytics training loop
        >>> on_fit_epoch_end(trainer)

    References:
        Ray Tune docs: https://docs.ray.io/en/latest/tune/index.html
    """
    if not trainer.stop and tune.get_context().get_trial_id():  # check if Ray Tune session is active
        tune.report({**trainer.metrics, "epoch": trainer.epoch + 1})


callbacks = (
    {
        "on_fit_epoch_end": on_fit_epoch_end,
    }
    if tune
    else {}
)
