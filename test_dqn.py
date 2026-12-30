from dataclasses import replace
import numpy as np
import torch
from slabstone.config import DQNConfig
from slabstone.rl.agent import DQNAgent


def test_dqn_shapes_and_one_update():
    cfg=replace(DQNConfig(),batch_size=8,replay_capacity=64,target_update_frequency=2)
    agent=DQNAgent(config=cfg,seed=123,device='cpu')
    state=np.zeros(12,dtype=np.float32)
    action=agent.act(state,explore=False)
    assert 0<=action<7
    for i in range(8):
        s=np.full(12,i,dtype=np.float32)
        ns=s+0.1
        agent.remember(s,i%7,float(i%2),ns,False)
    loss=agent.learn()
    assert isinstance(loss,float)
    assert np.isfinite(loss)
    assert agent.online(torch.zeros(1,12)).shape==(1,7)


def test_checkpoint_save_and_load(tmp_path):
    cfg=replace(DQNConfig(),batch_size=4,replay_capacity=16)
    agent=DQNAgent(config=cfg,seed=4,device='cpu')
    path=tmp_path/'agent.pt'
    agent.save(path)
    restored=DQNAgent(config=cfg,seed=8,device='cpu')
    restored.load(path)
    assert restored.observation_size==12
    assert restored.action_size==7
