from __future__ import absolute_import, division, print_function

from trainer import Trainer
from options import MonodepthOptions
options = MonodepthOptions()
opts = options.parse()


if __name__ == "__main__":
    if opts.seed is not None:
        import random, numpy as np, torch
        random.seed(opts.seed)
        np.random.seed(opts.seed)
        torch.manual_seed(opts.seed)
        torch.cuda.manual_seed_all(opts.seed)
    trainer = Trainer(opts)
    trainer.train()