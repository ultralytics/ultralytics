# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import os
from copy import copy

from ultralytics.cfg import CFG_INT_KEYS, TASK2DATA, TASK2METRIC, get_cfg, get_save_dir
from ultralytics.data.utils import check_cls_dataset, check_det_dataset, convert_ndjson_to_yolo_if_needed
from ultralytics.engine.tuner import DEFAULT_SPACE
from ultralytics.utils import DEFAULT_CFG, DEFAULT_CFG_DICT, LOGGER, NUM_THREADS, callbacks, checks, colorstr

RAY_SEARCH_ALG_REQUIREMENTS = {
    "random": None,
    "ax": "ax-platform<1.3",  # Ray Tune reads Objective.metric, removed in ax-platform 1.3
    "bayesopt": "bayesian-optimization<2",
    "bohb": ["hpbandster", "ConfigSpace"],
    "hyperopt": "hyperopt",
    "nevergrad": "nevergrad",
    "optuna": "optuna",
    "zoopt": "zoopt",
}


def _get_ray_search_alg_kind(search_alg):
    """Return the normalized Ray Tune search algorithm kind for known searcher objects.

    Args:
        search_alg (str | ray.tune.search.Searcher | None): The search algorithm to identify. Can be None, a string, or
            a Ray Tune searcher object.

    Returns:
        (str | None): The stripped, lowercased name for a non-empty string, the algorithm name for a recognized Ax,
            BayesOpt, BOHB, or ZOOpt searcher object, or None otherwise.
    """
    if search_alg is None:
        return None
    if isinstance(search_alg, str):
        return search_alg.strip().lower() or None

    cls = search_alg.__class__
    for kind, cls_name, mod_prefix in (
        ("ax", "AxSearch", "ray.tune.search.ax"),
        ("bayesopt", "BayesOptSearch", "ray.tune.search.bayesopt"),
        ("bohb", "TuneBOHB", "ray.tune.search.bohb"),
        ("zoopt", "ZOOptSearch", "ray.tune.search.zoopt"),
    ):
        if cls.__name__ == cls_name and cls.__module__.startswith(mod_prefix):
            return kind
    return None


def _resolve_ray_search_alg(search_alg, metric, space, iterations):
    """Resolve search algorithms and normalize Tune param_space for known Ray Tune searchers.

    Args:
        search_alg (str | object | None): The search algorithm to use. Can be a string name, a pre-instantiated Ray Tune
            searcher object, or None for default behavior.
        metric (str): The metric to maximize, e.g. 'metrics/mAP50-95(B)'.
        space (dict): The hyperparameter search space.
        iterations (int): The maximum number of trials to run.

    Returns:
        (tuple): A tuple containing (resolved_search_alg, tuner_param_space, resolved_search_alg_kind).
            - resolved_search_alg: The configured searcher or None.
            - tuner_param_space: The normalized parameter space for the tuner.
            - resolved_search_alg_kind: The normalized algorithm name or None.

    Raises:
        ValueError: If an unsupported search_alg string is provided or BOHB receives grid parameters.
        TypeError: If BOHB receives quantized or unsupported samplers.
        ModuleNotFoundError: If required dependencies for the chosen algorithm are not installed.
    """
    if search_alg is None:
        return None, space, None

    normalized = _get_ray_search_alg_kind(search_alg)
    is_str = isinstance(search_alg, str)
    if is_str:
        if not normalized:
            return None, space, None
        if normalized not in RAY_SEARCH_ALG_REQUIREMENTS:
            supported = ", ".join(sorted(RAY_SEARCH_ALG_REQUIREMENTS))
            raise ValueError(f"Unsupported Ray Tune search_alg '{search_alg}'. Supported values: {supported}.")
        if normalized == "random":
            return None, space, normalized
    elif normalized not in {"ax", "bohb", "zoopt"}:
        return search_alg, space, None

    try:
        if requirements := RAY_SEARCH_ALG_REQUIREMENTS.get(normalized):
            checks.check_requirements(requirements)

        if normalized == "ax":
            from ray.tune.search.ax.ax_search import AxSearch

            parameters = AxSearch.convert_search_space(space)
            if not is_str:
                return search_alg, {}, normalized
            from ax.service.ax_client import AxClient
            from ax.service.utils.instantiation import ObjectiveProperties

            ax_client = AxClient()
            ax_client.create_experiment(parameters=parameters, objectives={metric: ObjectiveProperties(minimize=False)})
            return AxSearch(ax_client=ax_client), {}, normalized

        if normalized in {"bohb", "zoopt"}:
            from ray.tune.search.variant_generator import parse_spec_vars
            from ray.tune.utils import flatten_dict

            resolved_vars, domain_vars, grid_vars = parse_spec_vars(flatten_dict(space, prevent_delimiter=True))
            fixed_param_space = {"/".join(str(p) for p in path): value for path, value in resolved_vars}
            if normalized == "bohb":
                import ConfigSpace
                from ray.tune.search.sample import Categorical, Float, Integer, LogUniform, Quantized, Uniform

                if grid_vars:
                    raise ValueError(
                        "Grid search parameters cannot be automatically converted to a TuneBOHB search space."
                    )
                cs = ConfigSpace.ConfigurationSpace()
                for path, domain in domain_vars:
                    par = "/".join(str(p) for p in path)
                    sampler = domain.get_sampler()
                    if isinstance(sampler, Quantized):
                        raise TypeError(
                            "TuneBOHB does not support quantized search spaces with the current ConfigSpace version."
                        )
                    if isinstance(domain, Float) and isinstance(sampler, (Uniform, LogUniform)):
                        cs.add(
                            ConfigSpace.UniformFloatHyperparameter(
                                par, lower=domain.lower, upper=domain.upper, log=isinstance(sampler, LogUniform)
                            )
                        )
                    elif isinstance(domain, Integer) and isinstance(sampler, (Uniform, LogUniform)):
                        # Tune integer search spaces are exclusive on the upper bound
                        cs.add(
                            ConfigSpace.UniformIntegerHyperparameter(
                                par, lower=domain.lower, upper=domain.upper - 1, log=isinstance(sampler, LogUniform)
                            )
                        )
                    elif isinstance(domain, Categorical) and isinstance(sampler, Uniform):
                        cs.add(ConfigSpace.CategoricalHyperparameter(par, choices=domain.categories))
                    else:
                        raise TypeError(
                            f"TuneBOHB does not support parameters of type {type(domain).__name__} "
                            f"with sampler type {type(sampler).__name__}."
                        )
                if is_str:
                    from ray.tune.search.bohb.bohb_search import TuneBOHB

                    search_alg = TuneBOHB(space=cs, metric=metric, mode="max")
                return search_alg, fixed_param_space, normalized

            from ray.tune.search.zoopt import ZOOptSearch

            dim_dict = ZOOptSearch.convert_search_space(space)
            if is_str:
                search_alg = ZOOptSearch(
                    algo="asracos", budget=iterations, dim_dict=dim_dict, metric=metric, mode="max"
                )
            return search_alg, fixed_param_space, normalized

        if normalized == "nevergrad":
            import nevergrad as ng
            from ray.tune.search.nevergrad import NevergradSearch

            return NevergradSearch(optimizer=ng.optimizers.OnePlusOne, metric=metric, mode="max"), space, normalized

        if normalized == "optuna":
            from optuna.samplers import TPESampler
            from ray.tune.search.optuna import OptunaSearch

            return (
                OptunaSearch(sampler=TPESampler(multivariate=True, constant_liar=True), metric=metric, mode="max"),
                space,
                normalized,
            )

        from ray.tune.search import create_searcher

        return create_searcher(normalized, metric=metric, mode="max"), space, normalized
    except (ImportError, ModuleNotFoundError) as e:
        raise ModuleNotFoundError(
            f"Ray Tune search_alg '{search_alg}' requires additional dependencies. Original error: {e}"
        ) from e


def run_ray_tune(
    model,
    space: dict | None = None,
    grace_period: int = 10,
    gpu_per_trial: int | None = None,
    iterations: int = 300,
    search_alg="optuna",
    **train_args,
):
    """Run hyperparameter tuning using Ray Tune.

    Args:
        model (YOLO): Model to run the tuner on.
        space (dict, optional): The hyperparameter search space. If not provided, uses default space.
        grace_period (int, optional): The grace period in epochs of the ASHA scheduler.
        gpu_per_trial (int, optional): The number of GPUs to allocate per trial.
        iterations (int, optional): The maximum number of trials to run.
        search_alg (str | ray.tune.search.Searcher | ray.tune.search.SearchAlgorithm, optional): Search algorithm to
            use. Defaults to Optuna multivariate TPE. Strings are resolved to supported Ray Tune searchers,
            pre-instantiated objects are reused, and known searchers with special Tune param_space requirements are
            normalized automatically.
        **train_args (Any): Additional arguments to pass to the `train()` method.

    Returns:
        (ray.tune.ResultGrid): A ResultGrid containing the results of the hyperparameter search.

    Raises:
        ModuleNotFoundError: If Ray Tune is not installed or the chosen search algorithm's dependencies are missing.

    Examples:
        >>> from ultralytics import YOLO
        >>> model = YOLO("yolo26n.pt")  # Load a YOLO26n model

        Start tuning hyperparameters for YOLO26n training on the COCO8 dataset
        >>> result_grid = model.tune(data="coco8.yaml", use_ray=True)
    """
    if "," in str(train_args.get("device", "")):
        raise ValueError(f"Ray Tune trains each trial on one GPU, not device={train_args['device']}")
    LOGGER.info("💡 Learn about RayTune at https://docs.ultralytics.com/integrations/ray-tune")
    try:
        checks.check_requirements(["ray>=2.41.0", "ray[tune]", "pydantic>=2.0"])

        import ray
        from ray import tune
        from ray.tune import RunConfig
        from ray.tune.schedulers import ASHAScheduler, HyperBandForBOHB
    except ImportError:
        raise ModuleNotFoundError('Ray Tune required but not found. To install run: pip install "ray[tune]"')

    default_space = {
        k: tune.randint(round(v[0]), round(v[1]) + 1) if k in CFG_INT_KEYS else tune.uniform(*v[:2])
        for k, v in DEFAULT_SPACE.items()
    }

    # Put the model in ray store
    task = model.task
    stored = copy(model)
    stored.predictor, stored.trainer, stored.callbacks = None, None, callbacks.get_default_callbacks()  # may not pickle
    model_in_store = ray.put(stored)
    base_name = train_args.pop("name", None) or "tune"

    def _tune(config):
        """Train the YOLO model with the specified hyperparameters and return results."""
        model_to_train = ray.get(model_in_store)  # get the model from ray store for tuning
        config = {**config, **train_args}

        # Set trial-specific name for W&B logging
        try:
            trial_id = tune.get_context().get_trial_id()
            trial_suffix = trial_id.split("_")[-1] if "_" in trial_id else trial_id
            config["name"] = f"{base_name}_{trial_suffix}"
        except Exception:
            # Not in Ray Tune context or error getting trial ID, use base name
            config["name"] = base_name

        results = model_to_train.train(**config)
        if isinstance(config.get("data"), (list, tuple)):
            runs = [m or {} for m in results.values()]  # None if training on a dataset failed
            key = "metrics/mAP" if any("metrics/mAP" in m for m in runs) else metric  # multi-label classification
            return {
                key: sum(m.get(key, m.get("fitness", 0.0)) for m in runs) / len(runs),
                "epoch": config.get("epochs") or DEFAULT_CFG_DICT["epochs"],
            }
        return {**results.results_dict, "epoch": model_to_train.trainer.epoch + 1}

    # Get search space
    if not space:
        space = default_space
        if _get_ray_search_alg_kind(search_alg) == "bayesopt":  # BayesOpt takes float ranges only
            space = {k: v for k, v in space.items() if k not in CFG_INT_KEYS}
        if not train_args.get("resume"):
            LOGGER.warning("Search space not provided, using default search space.")

    # Get dataset
    data = train_args.get("data", TASK2DATA[task])
    space = {**space, "data": data}  # copy so the caller's space dict is not mutated
    if "data" not in train_args:
        LOGGER.warning(f'Data not provided, using default "data={data}".')
    cfg = get_cfg(DEFAULT_CFG, {**train_args, "task": task, "exist_ok": train_args.pop("resume", False)})
    tune_dir = get_save_dir(cfg, name=base_name, mkdir=True)  # runs/{task}/{name}, resume w/ same dir
    restore = tune.Tuner.can_restore(tune_dir)
    metric = TASK2METRIC[task]
    if not restore:
        # download once; trials keep the original data (e.g. ul:// for Platform) and find the converted copy on disk
        for d in data if isinstance(data, (list, tuple)) else [data]:
            d = convert_ndjson_to_yolo_if_needed(d, cfg.fraction, split=cfg.split)
            info = (check_cls_dataset if task == "classify" else check_det_dataset)(d, split=cfg.split)
            metric = "metrics/mAP" if info.get("multi_label") else metric

    resolved_search_alg, tuner_param_space, resolved_search_alg_kind = _resolve_ray_search_alg(
        search_alg, metric, space, iterations
    )

    # Define the trainable function with allocated resources
    trainable_with_resources = tune.with_resources(_tune, {"cpu": NUM_THREADS, "gpu": gpu_per_trial or 0})

    # Define the scheduler for hyperparameter search
    max_t = train_args.get("epochs") or DEFAULT_CFG_DICT["epochs"] or 100
    kwargs = {"time_attr": "epoch", "metric": metric, "mode": "max", "max_t": max_t, "reduction_factor": 3}
    if resolved_search_alg_kind == "bohb":
        scheduler = HyperBandForBOHB(**kwargs)
    else:
        scheduler = ASHAScheduler(grace_period=min(grace_period, max_t), **kwargs)

    # Create the Ray Tune hyperparameter search tuner
    os.environ.setdefault("RAY_CHDIR_TO_TRIAL_DIR", "0")  # trials resolve relative runs_dir and data as in the caller
    if restore:
        LOGGER.info(f"{colorstr('Tuner: ')} Resuming tuning run {tune_dir}...")
        tuner = tune.Tuner.restore(str(tune_dir), trainable=trainable_with_resources, resume_errored=True)
    else:
        tuner = tune.Tuner(
            trainable_with_resources,
            param_space=tuner_param_space,
            tune_config=tune.TuneConfig(
                search_alg=resolved_search_alg,
                scheduler=scheduler,
                num_samples=iterations,
                trial_name_creator=lambda trial: f"{trial.trainable_name}_{trial.trial_id}",
                trial_dirname_creator=lambda trial: f"{trial.trainable_name}_{trial.trial_id}",
            ),
            run_config=RunConfig(storage_path=tune_dir.parent, name=tune_dir.name),
        )

    # Run the hyperparameter search
    tuner.fit()

    # Get the results of the hyperparameter search
    results = tuner.get_results()

    # Shut down Ray to clean up workers
    ray.shutdown()

    return results
