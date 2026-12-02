def get_experiment_metadata(experiment_name: str) -> dict[str, str]:
    """
    Extract metadata from the experiment folder name (experiment-ID).

    Example: YOLO26|dataset=UAVDT|split=train-daylight-car-stride5|seed=0|ep=40|model=yolo26s|GPU=A100

    :param experiment_name: Experiment folder name.
    :return: Experiment metadata dictionary (keys: dataset, split, seed, ep, model, GPU).
    """

    metadata = {}

    for token in experiment_name.split('|'):
        if '=' in token:
            key, value = token.split('=', 1)
            metadata[key] = value

    return metadata
