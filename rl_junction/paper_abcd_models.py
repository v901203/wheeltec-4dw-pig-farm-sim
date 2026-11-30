"""Paper comparison: equal causal histories and shared structured action decoder."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from phase_junction_bc import HISTORY,OBS_SIZE,SCALE,network,contract,digest


class TemporalEncoder(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.project=nn.Linear(OBS_SIZE,width)
        self.position=nn.Parameter(torch.zeros(1,HISTORY,width))
        nn.init.normal_(self.position,std=.02)
        layer=nn.TransformerEncoderLayer(width,4,width*2,dropout=0.,
            activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width)
        self.register_buffer('mask',torch.triu(torch.ones(HISTORY,HISTORY,dtype=torch.bool),1))

    def forward(self,x):
        x=x.reshape(-1,HISTORY,OBS_SIZE)
        return self.norm(self.encoder(self.project(x)+self.position,mask=self.mask)[:,-1])


class TemporalGains(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=TemporalEncoder();self.head=nn.Linear(96,5)

    def forward(self,x):
        shape=x.shape[:-1]
        return self.head(self.encoder(x)).reshape(*shape,5)


def bc_network(architecture):
    model=network()
    if architecture=='transformer':model.actor=TemporalGains()
    elif architecture!='mlp':raise ValueError('Unknown architecture')
    return model


class PaperBCPolicy:
    def __init__(self,path):
        path=Path(path)
        self.metadata=json.loads(path.with_suffix('.json').read_text())
        if self.metadata.get('schema')!='paper_abcd_bc_v1':raise ValueError('Not a paper BC model')
        if self.metadata['runtime_contract']!=json.loads(json.dumps(contract())):
            raise ValueError('Frozen runtime contract changed')
        if digest(path)!=self.metadata['weights_sha256']:raise ValueError('Corrupt paper BC weights')
        self.model=bc_network(self.metadata['architecture'])
        self.model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.model.eval()
        self.inference_ms=[]
        for p in self.model.parameters():p.requires_grad_(False)

    def __call__(self,history):
        x=np.asarray(history,dtype=np.float32)
        if x.shape!=(HISTORY,OBS_SIZE) or not np.isfinite(x).all():raise ValueError('Invalid history')
        start=time.perf_counter()
        with torch.inference_mode():a=self.model(torch.from_numpy(x)).numpy()*SCALE
        self.inference_ms.append((time.perf_counter()-start)*1000)
        if a.shape!=(2,) or not np.isfinite(a).all():raise ValueError('Invalid BC action')
        return a


class PaperFeatures(BaseFeaturesExtractor):
    def __init__(self,observation_space,architecture,mean,std,key='actor'):
        super().__init__(observation_space,97)
        self.key=key;self.architecture=architecture
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.tensor(std,dtype=torch.float32))
        if architecture=='transformer':self.encoder=TemporalEncoder()
        elif architecture=='mlp':
            self.encoder=nn.Sequential(nn.Linear(HISTORY*OBS_SIZE,128),nn.Tanh(),nn.Linear(128,96),nn.Tanh())
        else:raise ValueError('Unknown architecture')

    def forward(self,observations):
        raw=observations[self.key]
        history=raw[...,:-1].reshape(-1,HISTORY,OBS_SIZE)
        normalized=torch.clamp((history-self.mean)/self.std,-10.,10.)
        features=self.encoder(normalized if self.architecture=='transformer' else normalized.flatten(1))
        return torch.cat((features,raw[...,-1:]),dim=-1)


class PaperActorCritic(ActorCriticPolicy):
    def __init__(self,observation_space,action_space,lr_schedule,architecture,mean,std,**kwargs):
        features=dict(architecture=architecture,mean=mean,std=std)
        kwargs.update(features_extractor_class=PaperFeatures,
            features_extractor_kwargs=dict(features,key='actor'),share_features_extractor=False)
        super().__init__(observation_space,action_space,lr_schedule,**kwargs)
        # Fresh causal history to the critic, cached BC history to the actor.
        self.vf_features_extractor=PaperFeatures(observation_space,**features,key='critic')
        # Both encoders are trainable; rebuild before learning/loading optimizer state.
        self.optimizer=self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)
