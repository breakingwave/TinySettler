import copy
import os
import torch
from torch import nn
import numpy as np

class ActionCritic(nn.Module):
    def __init__(self,actor,depths=(2,3)):
        super().__init__()
        self.body=copy.deepcopy(actor.body)
        self.heads=nn.ModuleDict({str(d):nn.Linear(512,332) for d in depths})
        with torch.no_grad():
            for head in self.heads.values():
                head.weight.copy_(actor.value.weight.expand_as(head.weight))
                head.bias.fill_(actor.value.bias.item())
        self.requires_grad_(True)
    def forward(self,x,depth):
        return self.heads[str(depth)](self.body(x))

def policy_choices(logits,legal,values=None,margin=0.):
    options=legal[np.argsort(-logits[legal],kind="stable")][:4]
    if values is None: return options,int(options[0])
    v=values[options];i=int(np.argmax(v))
    return options,int(options[i] if v[i]-v[0]>margin else options[0])

def save(path,state):
    tmp=path.with_name(path.name+'.tmp');torch.save(state,tmp);os.replace(tmp,path)
