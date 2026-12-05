from pathlib import Path
from types import SimpleNamespace as NS
import importlib.util
import json
import torch
from mjlab.managers import SceneEntityCfg
from instinct_mj.tasks.stairs.mdp.rewards_ppo import (
    feet_clearance_bonus, feet_stride_bonus, stand_hop_penalty, flight_penalty, climb_progress,
)
from instinct_mj.tasks.stairs.mdp.curriculums import terrain_levels_by_travel
from instinct_mj.tasks.stairs.mdp.events import record_stair_start_z
from instinct_mj.rl.stairs_ssr.terrain import TerrainGeometry
from instinct_mj.rl.stairs_ssr.config import SSRConfig
import instinct_mj.rl.terrain_sampler as sampler_module

class Scene(dict):
    pass

out={}
foot_cfg=SceneEntityCfg('robot',body_ids=[0,1])
force=torch.zeros(1,2,3,3);force[:,1,:,2]=100.
data=NS(body_link_pos_w=torch.tensor([[[0.,.1,.1],[0.,-.1,.058]]]),
        body_link_lin_vel_w=torch.zeros(1,2,3),root_link_pos_w=torch.tensor([[0.,0.,.8]]),
        root_link_lin_vel_w=torch.zeros(1,3),root_link_lin_vel_b=torch.zeros(1,3),heading_w=torch.zeros(1))
scene=Scene(robot=NS(data=data),contact_forces=NS(data=NS(force_history=force)))
cmd=torch.tensor([[.4,0.,0.]])
env=NS(scene=scene,device='cpu',command_manager=NS(get_command=lambda _:cmd))
original_sampler=sampler_module.get_sampler
sampler_module.get_sampler=lambda *args: NS(foot_patch_world=lambda xy:torch.zeros(*xy.shape[:-1],15))
try:
    out['held_swing_foot']={'clearance_raw':float(feet_clearance_bonus(env,asset_cfg=foot_cfg)),
                          'flight_raw':float(flight_penalty(env)),
                          'clearance_reward_per_step':float(feet_clearance_bonus(env,asset_cfg=foot_cfg))*.02*8}
    data.body_link_lin_vel_w[0,0,0]=1.2
    forward=float(feet_stride_bonus(env,asset_cfg=foot_cfg))
    data.body_link_lin_vel_w[0,0,0]=-1.2
    backward=float(feet_stride_bonus(env,asset_cfg=foot_cfg))
    out['zero_net_swing_cycle']={'forward_raw':forward,'backward_raw':backward,'two_step_stride_reward':(forward+backward)*.02*10}
    cmd[:]=torch.tensor([[0.,0.,.6]])
    out['yaw_only_command']={'stand_hop_raw':float(stand_hop_penalty(env)),
                            'stand_hop_reward':float(stand_hop_penalty(env))*(-25)*.02,
                            'clearance_raw':float(feet_clearance_bonus(env,asset_cfg=foot_cfg))}
    env._stairs_prev_z=torch.tensor([.8])
    data.root_link_pos_w[0,2]=.85
    up=float(climb_progress(env));data.root_link_pos_w[0,2]=.8
    down=float(climb_progress(env))
    out['zero_net_body_bob']={'up_raw':up,'down_raw':down,'two_step_reward':(up+down)*30*.02}
finally:
    sampler_module.get_sampler=original_sampler

class Terrain:
    def __init__(self):
        self.terrain_types=torch.tensor([1,2]);self.terrain_levels=torch.zeros(2,dtype=torch.long)
    def update_env_origins(self,ids,up,down):self.promoted=up.clone()
terrain=Terrain()
scene=Scene(robot=NS(data=NS(root_link_pos_w=torch.tensor([[0.,1.,.92],[0.,1.,.65]]))))
scene.terrain=terrain;scene.env_origins=torch.zeros(2,3)
cmdterm=NS(metrics={'tracking_exp_vel_xy':torch.ones(2)*.8,'tracking_exp_vel_yaw':torch.ones(2)*.8},is_standing_env=torch.zeros(2,dtype=torch.bool))
env=NS(scene=scene,_stairs_start_z=torch.tensor([.8,.8]),command_manager=NS(get_term=lambda _:cmdterm),reset_terminated=torch.tensor([False,True]))
terrain_levels_by_travel(env,torch.arange(2),min_travel_up=.8,min_climb_up=.1,min_drop_down=.1)
out['curriculum_remaining_loophole']={'sideways_body_raise_promoted':bool(terrain.promoted[0]),'sideways_fallen_down_promoted':bool(terrain.promoted[1])}
env._stairs_prev_z=torch.tensor([.1,.52])
record_stair_start_z(env,torch.tensor([0]))
out['reset_fix_verified']={'reset_row':float(env._stairs_prev_z[0]),'untouched_row':float(env._stairs_prev_z[1])}

g=TerrainGeometry(torch.zeros(101,101),0,0)
cfg=SSRConfig();cfg.guidance_min_level=1
root=torch.tensor([[1.2,1.2,.8]]);sole=torch.tensor([[[1.2,1.1,0.],[1.2,1.3,0.]]])
def model(s,a):return torch.ones(1,2,2)*100,torch.ones(1,2)*.01
values=[]
for level in (0,1):
    reward,rho=g.guidance(model,torch.zeros(1,399),torch.zeros(1,29),root,torch.zeros(1),sole,torch.zeros(1,2),torch.tensor([[True,False]]),torch.tensor([level]),100000,cfg)
    values.append({'level':level,'reward':float(reward),'rho':rho.tolist()})
out['bad_imagined_landing_gate']=values

# Execute the repository evaluator on synthetic sensor sequences, not a physics rollout.
path=Path('/home/aimech/Project/unitree/staris-mj/scripts/stairs/eval_stairs.py')
spec=importlib.util.spec_from_file_location('stairs_eval_probe',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
robot=NS(joint_names=[],body_names=['left_ankle_roll_link','right_ankle_roll_link'],data=NS(
    root_link_pos_w=torch.tensor([[0.,0.,.8]]),root_link_quat_w=torch.tensor([[1.,0.,0.,0.]]),
    body_link_pos_w=torch.tensor([[[0.,.1,.058],[0.,-.1,.058]]]),
    body_link_quat_w=torch.tensor([[[1.,0.,0.,0.],[1.,0.,0.,0.]]])))
contact=NS(data=NS(current_air_time=torch.ones(1,2)*.1))
env=NS(scene=Scene(robot=robot,contact_forces=contact),step_dt=.02)
class Vec:
    k=0
    def get_observations(self):return torch.zeros(1,1)
    def step(self,action):
        k=self.k;self.k+=1
        robot.data.root_link_pos_w[0,2]=.8+.03*(k//2)
        contact.data.current_air_time[:]=0 if k%2==0 else .1
        robot.data.body_link_pos_w[0,:,2]=.058 if k%2==0 else .12
        return torch.zeros(1,1),torch.zeros(1),torch.zeros(1,dtype=torch.bool),{}
v=Vec();result=mod.evaluate_trial(env,v,lambda _:torch.zeros(1,29),.14,.02)
out['evaluator_flat_synchronous_contacts']={k:result[k] for k in ['treads','alt','landings','landings_L','landings_R','dz','dx']}
print(json.dumps(out,indent=2))
Path('/tmp/ssr_failure_probes.json').write_text(json.dumps(out,indent=2))
