import numpy as np
from pathlib import Path
import sys
import torch
from mix import scenario
from brake import moving
from policy_outer import greedy,costs
STYLE='soft_broad_50'
def rule(x,h):
    y,q=scenario(x,h,STYLE);f,a=costs(x,y)
    return torch.where(moving(h)[:,None],greedy(f,a,q,32),greedy(f,a,q,0))
