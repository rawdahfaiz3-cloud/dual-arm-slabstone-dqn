"""Use a trained DQN to make the final contact adjustment in RoboDK.

Run after create_station.py and run_dual_arm_demo.py. A baseline option is
provided only to verify the integration path; it is not a learned policy.
"""
from pathlib import Path
import argparse, csv, sys, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from slabstone.config import SimulationConfig, DQNConfig
from slabstone.environment import SlabstoneInstallationEnv, ACTION_NAMES
from slabstone.rl.agent import DQNAgent
from robodk.robolink import Robolink, ITEM_TYPE_ROBOT, ITEM_TYPE_FRAME, ITEM_TYPE_OBJECT, ITEM_TYPE_TOOL, COLLISION_ON
from robodk.robomath import transl, rotx, roty, invH


def move_pair_linear(left,right,left_pose,right_pose):
    # Preflight each Cartesian segment with RoboDK's linear-move validator.
    for robot, pose, label in ((left,left_pose,'left'),(right,right_pose,'right')):
        start=robot.Joints()
        try: result=robot.MoveL_Test(start,pose,5.0)
        finally: robot.setJoints(start)
        if result != 0:
            raise RuntimeError(f'{label} MoveL_Test failed (code {result}); stop and adjust the target/path.')
    left.MoveL(left_pose,blocking=False)
    right.MoveL(right_pose,blocking=False)
    while left.Busy() or right.Busy(): time.sleep(0.03)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--policy',choices=['dqn','baseline'],default='dqn')
    parser.add_argument('--model',type=Path,default=ROOT/'models'/'dqn_slabstone.pt')
    parser.add_argument('--max-steps',type=int,default=30)
    args=parser.parse_args()
    RDK=Robolink()
    left=RDK.Item('LeftArm',ITEM_TYPE_ROBOT); right=RDK.Item('RightArm',ITEM_TYPE_ROBOT)
    world=RDK.Item('ProjectWorld',ITEM_TYPE_FRAME); axes=RDK.Item('InstallationAxes',ITEM_TYPE_FRAME)
    panel=RDK.Item('Slabstone',ITEM_TYPE_OBJECT)
    left_tool=RDK.Item('LeftSuctionTCP',ITEM_TYPE_TOOL); right_tool=RDK.Item('RightSuctionTCP',ITEM_TYPE_TOOL)
    required=[left,right,world,axes,panel,left_tool,right_tool]
    if not all(x.Valid() for x in required): raise RuntimeError('Station items missing. Run create_station.py first.')
    if panel.Parent().Name()!=left_tool.Name():
        raise RuntimeError('Slabstone must still be attached to LeftSuctionTCP. Run run_dual_arm_demo.py first.')
    if args.policy=='dqn' and not args.model.exists():
        raise RuntimeError(f'DQN checkpoint not found: {args.model}. Train first with scripts/train_dqn.py.')
    left.setPoseFrame(world); right.setPoseFrame(world)
    left.setPoseTool(left_tool); right.setPoseTool(right_tool)
    left.setSpeed(50,20,30,20); right.setSpeed(50,20,30,20)
    RDK.setCollisionActive(COLLISION_ON)

    cfg=SimulationConfig()
    env=SlabstoneInstallationEnv(cfg,seed=cfg.seed)
    agent=DQNAgent(12,7,DQNConfig(),seed=cfg.seed)
    if args.policy=='dqn': agent.load(args.model)
    state=env.reset()

    # Capture each TCP's fixed transform relative to the panel at the grasp pose.
    panel_pose=panel.PoseAbs()
    world_pose = world.PoseAbs()
    left_tcp_world = world_pose * left.Pose()
    right_tcp_world = world_pose * right.Pose()
    panel_to_left_tcp=invH(panel_pose)*left_tcp_world
    panel_to_right_tcp=invH(panel_pose)*right_tcp_world
    desired_panel_pose=panel_pose
    axis_pose=axes.PoseAbs()  # fixed project frame: local +Z points toward the wall
    axis_inv=invH(axis_pose)
    output=ROOT/'results'/'robodk_dqn_actions.csv'
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['step','action','reward','status','left_fz_n','right_fz_n','translation_z_m'])
        writer.writeheader()
        for step in range(1,min(args.max_steps,cfg.max_adjustment_steps)+1):
            action=1 if args.policy=='baseline' else agent.act(state,explore=False)
            next_state,reward,done,info=env.step(action)
            if action!=0:
                if action==1: local_delta=transl(0,0,cfg.translation_increment_m*1000)
                elif action==2: local_delta=transl(0,0,-cfg.translation_increment_m*1000)
                elif action==3: local_delta=rotx(cfg.rotation_x_increment_rad)
                elif action==4: local_delta=rotx(-cfg.rotation_x_increment_rad)
                elif action==5: local_delta=roty(cfg.rotation_y_increment_rad)
                else: local_delta=roty(-cfg.rotation_y_increment_rad)
                world_delta=axis_pose*local_delta*axis_inv
                if action in (3,4,5,6):
                    # Rotate about current panel centre, not the station origin.
                    p=desired_panel_pose.Pos()
                    world_delta=transl(p)*world_delta*transl(-p[0],-p[1],-p[2])
                desired_panel_pose=world_delta*desired_panel_pose
                left_target=desired_panel_pose*panel_to_left_tcp
                right_target=desired_panel_pose*panel_to_right_tcp
                move_pair_linear(left,right,left_target,right_target)
            writer.writerow({'step':step,'action':ACTION_NAMES[action],'reward':reward,'status':info['status'],
                             'left_fz_n':float(next_state[2]),'right_fz_n':float(next_state[8]),
                             'translation_z_m':info['translation_z_m']})
            print(f"step={step:02d} action={ACTION_NAMES[action]:16s} "
                  f"FzL={next_state[2]:7.2f} N FzR={next_state[8]:7.2f} N {info['status']}")
            state=next_state
            if done:
                if info['status']=='success':
                    panel.setParentStatic(world)
                    print('Installation contact condition satisfied. Panel detached to world; no .rdk file was saved.')
                else:
                    print('Episode failed; panel remains held. See CSV and adjust model/targets.')
                break
    print('Action log:',output)

if __name__=='__main__': main()
