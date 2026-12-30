"""Preflight all generated target poses in the user's actual RoboDK station.

Performs a safe live reset first: restores the panel/suction-visual collision
pairs, detaches and parks Slabstone away from the robots, runs the six
single-arm MoveJ_Test checks, moves both arms to their approach targets, then
restores the panel to its pickup state. No .rdk file is saved or modified.
"""
import time

from robodk.robomath import eye, transl, rotx
from robodk.robolink import (
    Robolink,
    ITEM_TYPE_ROBOT,
    ITEM_TYPE_FRAME,
    ITEM_TYPE_TARGET,
    ITEM_TYPE_OBJECT,
    COLLISION_ON,
)


def main():
    RDK = Robolink()
    left = RDK.Item('LeftArm', ITEM_TYPE_ROBOT)
    right = RDK.Item('RightArm', ITEM_TYPE_ROBOT)
    world = RDK.Item('ProjectWorld', ITEM_TYPE_FRAME)
    panel = RDK.Item('Slabstone', ITEM_TYPE_OBJECT)
    pick_frame = RDK.Item('SlabstonePickFrame', ITEM_TYPE_FRAME)
    left_visual = RDK.Item('LeftSuctionTCP_Visual', ITEM_TYPE_OBJECT)
    right_visual = RDK.Item('RightSuctionTCP_Visual', ITEM_TYPE_OBJECT)
    required = (left, right, world, panel, pick_frame, left_visual, right_visual)
    if not all(x.Valid() for x in required):
        raise RuntimeError('Run create_station.py and verify item names first.')

    left.setPoseFrame(world); right.setPoseFrame(world)
    RDK.setCollisionActive(COLLISION_ON)

    # Restore the intended panel/suction-visual contact pairs before resetting.
    RDK.setCollisionActivePair(COLLISION_ON, panel, left_visual)
    RDK.setCollisionActivePair(COLLISION_ON, panel, right_visual)

    # Detach the panel and park it away from the robots for a clean preflight.
    panel.setParentStatic(world)
    panel.setPose(transl(0, 600, 1400) * rotx(-1.5707963267948966))

    rows = [('LeftArm', 'L_Approach', left), ('RightArm', 'R_Approach', right),
            ('LeftArm', 'L_Grasp', left), ('RightArm', 'R_Grasp', right),
            ('LeftArm', 'L_Install', left), ('RightArm', 'R_Install', right)]
    failed = []
    for robot_name, target_name, robot in rows:
        target = RDK.Item(target_name, ITEM_TYPE_TARGET)
        if not target.Valid():
            print(target_name, ': MISSING'); failed.append(target_name); continue
        start = robot.Joints(); goal = target.Joints()
        if not goal.list():
            print(target_name, ': NO IK SOLUTION'); failed.append(target_name); continue
        try: result = robot.MoveJ_Test(start, goal, 2.0)
        finally: robot.setJoints(start)
        if result == 0:
            print(target_name, ': reachable, no collision reported for this single-arm path')
        else:
            pair_names = [
                f'{first.Name()} <-> {second.Name()}'
                for first, second in RDK.CollisionPairs()
            ]
            print(target_name, ': FAILED; MoveJ_Test result =', result,
                  '; collision pairs:', pair_names)
            failed.append(target_name)
    if failed:
        raise SystemExit('Preflight failed for: ' + ', '.join(failed)
                         + '. Reposition robot bases or retarget in RoboDK.')

    # Move both arms simultaneously to their approach targets.
    left_approach = RDK.Item('L_Approach', ITEM_TYPE_TARGET)
    right_approach = RDK.Item('R_Approach', ITEM_TYPE_TARGET)
    left.MoveJ(left_approach, blocking=False)
    right.MoveJ(right_approach, blocking=False)
    time.sleep(0.1)
    while left.Busy() or right.Busy():
        time.sleep(0.05)

    # Restore the panel to its configured pickup state.
    panel.setParentStatic(pick_frame)
    panel.setPose(eye())

    print('Panel parent:', panel.Parent().Name())
    print('Panel abs pos:', panel.PoseAbs().Pos())
    print('Live station reset and preflight complete; no .rdk file was saved.')


if __name__ == '__main__': main()
