"""Create the slabstone installation cell in an open RoboDK station.

Before running: import two compatible robot models from the RoboDK library and
rename their station-tree items exactly LeftArm and RightArm. Position both
robot bases so their reach envelopes cover the two grasping points.
Run this script using RoboDK's Python program or an interpreter with `robodk`.
"""
from pathlib import Path
from robodk.robolink import Robolink, ITEM_TYPE_ROBOT, ITEM_TYPE_FRAME, ITEM_TYPE_OBJECT, ITEM_TYPE_TARGET, ITEM_TYPE_TOOL
from robodk.robomath import eye, transl, rotx

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
OUTPUT = ROOT / 'Dual_Arm_Slabstone.rdk'


def require_item(RDK, name, item_type):
    item = RDK.Item(name, item_type)
    if not item.Valid():
        raise RuntimeError(
            f"Required RoboDK item '{name}' was not found. Import two robot models and rename them LeftArm and RightArm."
        )
    return item


def add_target(RDK, name, world_frame, robot, pose):
    # Reuse an existing named target if the macro is run more than once.
    target = RDK.Item(name, ITEM_TYPE_TARGET)
    if target.Valid():
        target.Delete()
    target = RDK.AddTarget(name, world_frame, robot)
    target.setAsCartesianTarget()
    target.setPose(pose)  # pose is expressed in the identity ProjectWorld frame
    target.setRobot(robot)
    return target


def main():
    RDK = Robolink()
    left = require_item(RDK, 'LeftArm', ITEM_TYPE_ROBOT)
    right = require_item(RDK, 'RightArm', ITEM_TYPE_ROBOT)
    RDK.setRunMode(1)  # RUNMODE_SIMULATE

    # World frame is the global XYZ coordinate system (millimetres).
    world = RDK.Item('ProjectWorld', ITEM_TYPE_FRAME)
    if world.Valid(): world.Delete()
    world = RDK.AddFrame('ProjectWorld')
    world.setPoseAbs(eye())

    # Installation frame: its local +Z axis points toward the wall (+world Y).
    install_axes = RDK.Item('InstallationAxes', ITEM_TYPE_FRAME)
    if install_axes.Valid(): install_axes.Delete()
    install_axes = RDK.AddFrame('InstallationAxes', world)
    install_axes.setPose(transl(0, 0, 0) * rotx(-1.5707963267948966))

    # Wall is a root object; near face is at Y=960 mm.
    old_wall = RDK.Item('InstallationWall', ITEM_TYPE_OBJECT)
    if old_wall.Valid(): old_wall.Delete()
    wall = RDK.AddFile(str(MODELS / 'wall.stl'))
    wall.setName('InstallationWall')
    wall.setPoseAbs(transl(0, 980, 650))
    try: wall.setColor([0.72, 0.74, 0.78, 1.0])
    except Exception: pass

    # Panel pick frame and installation frame. Panel is 500 x 500 x 50 mm.
    pick_frame = RDK.Item('SlabstonePickFrame', ITEM_TYPE_FRAME)
    if pick_frame.Valid(): pick_frame.Delete()
    pick_frame = RDK.AddFrame('SlabstonePickFrame', world)
    pick_pose = transl(0, 600, 650) * rotx(-1.5707963267948966)
    pick_frame.setPose(pick_pose)

    install_frame = RDK.Item('SlabstoneInstallFrame', ITEM_TYPE_FRAME)
    if install_frame.Valid(): install_frame.Delete()
    install_frame = RDK.AddFrame('SlabstoneInstallFrame', world)
    install_pose = transl(0, 895, 650) * rotx(-1.5707963267948966)
    install_frame.setPose(install_pose)

    old_panel = RDK.Item('Slabstone', ITEM_TYPE_OBJECT)
    if old_panel.Valid(): old_panel.Delete()
    panel = RDK.AddFile(str(MODELS / 'slabstone_panel.stl'), pick_frame)
    panel.setName('Slabstone')
    panel.setPose(eye())
    try: panel.setColor([0.78, 0.78, 0.82, 1.0])
    except Exception: pass

    # Two TCPs. Their +Z axes are aligned with the panel's installation normal.
    # Remove earlier versions so re-running the builder does not create duplicates.
    for old_name in ('LeftSuctionTCP', 'RightSuctionTCP'):
        old_tool = RDK.Item(old_name, ITEM_TYPE_TOOL)
        if old_tool.Valid(): old_tool.Delete()
    left_tool = left.AddTool(transl(0, 0, 80), 'LeftSuctionTCP')
    right_tool = right.AddTool(transl(0, 0, 80), 'RightSuctionTCP')
    for tool in (left_tool, right_tool):
        try:
            visual = RDK.AddFile(str(MODELS / 'suction_pad.stl'), tool)
            visual.setName(tool.Name() + '_Visual')
        except Exception as exc:
            print('Note: TCP created; optional suction visual not attached:', exc)
    left.setPoseFrame(world); right.setPoseFrame(world)
    left.setPoseTool(left_tool); right.setPoseTool(right_tool)
    left.setSpeed(100, 30, 60, 30)
    right.setSpeed(100, 30, 60, 30)

    # TCPs grasp the back face of the slab. Local panel +Z points to wall.
    local_left = transl(-150, 0, -25)
    local_right = transl(150, 0, -25)
    approach_offset = transl(0, 0, -160)
    targets = [
        ('L_Approach', left, pick_pose * local_left * approach_offset),
        ('R_Approach', right, pick_pose * local_right * approach_offset),
        ('L_Grasp', left, pick_pose * local_left),
        ('R_Grasp', right, pick_pose * local_right),
        ('L_Install', left, install_pose * local_left),
        ('R_Install', right, install_pose * local_right),
    ]
    for name, robot, pose in targets:
        add_target(RDK, name, world, robot, pose)

    # Nine non-colliding reference frames indicate the spring-array locations.
    # The actual spring forces are calculated in Python, not by solid RoboDK parts.
    grid = [-200, 0, 200]
    count = 0
    for yy in grid:
        for xx in grid:
            count += 1
            old = RDK.Item(f'SpringPoint_{count}', ITEM_TYPE_FRAME)
            if old.Valid(): old.Delete()
            marker = RDK.AddFrame(f'SpringPoint_{count}', install_frame)
            marker.setPose(transl(xx, yy, 25))

    RDK.Save(str(OUTPUT))
    print('\nStation created:', OUTPUT)
    print('Robots:', left.Name(), 'and', right.Name())
    print('Robot axes:', len(left.Joints().list()), 'and', len(right.Joints().list()))
    print('IMPORTANT: target reachability depends on the robot models and base poses you selected.')
    print('Run robodk_macros/run_dual_arm_demo.py only after checking all six targets in RoboDK.')

if __name__ == '__main__':
    main()
