from __future__ import absolute_import, division, print_function

import random

import numpy as np
import torch

from options import SeamlessOptions
from trainer import Trainer

if __name__ == "__main__":
    opts = SeamlessOptions().parse()
    if opts.seed is not None:
        random.seed(opts.seed)
        np.random.seed(opts.seed)
        torch.manual_seed(opts.seed)
        torch.cuda.manual_seed_all(opts.seed)
    Trainer(opts).train()
