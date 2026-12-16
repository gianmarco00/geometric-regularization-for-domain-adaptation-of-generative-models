import argparse
from pathlib import Path

from domain_knowledge_analysis.experiments import Experiment

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "lora_vae_mnist.yaml"


def main():
    parser = argparse.ArgumentParser(description="Adapt a source VAE with LoRA and score the adapted model.")
    parser.add_argument("configs", nargs="*", type=Path, default=[DEFAULT_CONFIG], help="LoRA YAML files.")
    args = parser.parse_args()

    for config_path in args.configs:
        experiment = Experiment(config_path)
        print(f"Running {config_path.name} experiment")
        experiment.score_adaptation()


if __name__ == "__main__":
    main()
