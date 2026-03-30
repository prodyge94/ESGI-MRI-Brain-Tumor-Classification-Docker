from train import load_settings, run_training


def run_train_classifier_job() -> dict:
    settings = load_settings("conf/train.demo.yaml")
    return run_training(settings)
