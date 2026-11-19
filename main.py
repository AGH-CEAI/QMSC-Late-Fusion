import yaml

import evaluations.kernel_evaluations as eval
import experiments.hidden_manifold.kta as exp


def main():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    exp.run_multiple_kta_exp()


if __name__ == "__main__":
    main()
