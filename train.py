import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf


@hydra.main(version_base="1.3", config_path="configs/", config_name="train")
def main(cfg):
    print(OmegaConf.to_yaml(cfg))


if __name__ == "__main__":
    main()
