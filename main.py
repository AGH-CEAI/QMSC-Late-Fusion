import yaml

import evaluations.kernel_evaluations as eval
import experiments.hidden_manifold.g_difference as exp


def main():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    exp.g_compare_best_pqks()


if __name__ == "__main__":
    main()
