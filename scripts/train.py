"""Train CECL.

    python scripts/train.py configs/cecl.yaml [more.yaml ...] [key=value ...]

YAML files are merged in order, then ``key=value`` overrides (OmegaConf dot-list) apply.
"""

import logging
import sys

from omegaconf import OmegaConf

from allocentric.train import train


def main() -> None:
    files = [a for a in sys.argv[1:] if a.endswith((".yaml", ".yml"))]
    if not files:
        raise SystemExit(__doc__)
    overrides = [a for a in sys.argv[1:] if a not in files]
    cfg = OmegaConf.merge(*map(OmegaConf.load, files), OmegaConf.from_dotlist(overrides))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(cfg)


if __name__ == "__main__":
    main()
