import argparse
from pathlib import Path

from domain_knowledge_analysis.experiments import Experiment
from domain_knowledge_analysis.utils import load_config


def main():
    parser = argparse.ArgumentParser(description="Train a source VAE from scratch.")
    parser.add_argument("config", type=Path, help="Source VAE YAML file with pretrained_model: null.")
    args = parser.parse_args()
    if load_config(args.config)["pretrained_model"]:
        parser.error("Config must set pretrained_model: null.")
    Experiment(args.config)


if __name__ == "__main__":
    main()
