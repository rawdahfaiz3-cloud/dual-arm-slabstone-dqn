"""Run pick, synchronized transport and installation positioning.

The slab is kinematically parented to the master (left) TCP during transport.
The right arm follows its matching object-relative TCP target.

This is a kinematic dual-grasp representation, not a finite-compliance
two-parent constraint or force-controlled grasp simulation.

This macro does not save or modify any .rdk file on disk.
"""

import math
import time

from robodk.robomath import eye
from robodk.robolink import (
    Robolink,
    ITEM_TYPE_ROBOT,
    ITEM_TYPE_FRAME,
    ITEM_TYPE_TARGET,
    ITEM_TYPE_TOOL,
    ITEM_TYPE_OBJECT,
    COLLISION_ON,
    COLLISION_OFF,
)


def get(RDK, name, kind):
    """Return a required station item or stop with a clear error."""
    item = RDK.Item(name, kind)
    if not item.Valid():
        raise RuntimeError(
            f"Missing station item: {name}. "
            "Verify the item name in the open RoboDK station."
        )
    return item


def check_reachable_collision(RDK, robot, target, label):
    """Check one target while restoring the robot's original joints."""
    start = robot.Joints()
    goal = target.Joints()
    goal_values = goal.list()

    if not goal_values:
        raise RuntimeError(
            f"{label}: no inverse-kinematics solution. "
            "Reposition the robot base or adjust the target."
        )

    try:
        collisions = robot.MoveJ_Test(start, goal, 2.0)
    finally:
        robot.setJoints(start)

    if collisions != 0:
        pair_names = [
            f"{first.Name()} <-> {second.Name()}"
            for first, second in RDK.CollisionPairs()
        ]
        raise RuntimeError(
            f"{label}: MoveJ_Test reported "
            f"{collisions} collision(s)/path issue(s). "
            f"Current collision pairs: {pair_names}. "
            "Adjust the targets before continuing."
        )


def move_single(RDK, robot, target, label):
    """Preflight and execute one blocking joint movement."""
    check_reachable_collision(RDK, robot, target, label)
    robot.MoveJ(target, blocking=True)
    time.sleep(0.2)


def move_single_linear(RDK, robot, end_target, label):
    """Preflight and execute one blocking linear movement to a target."""
    start = robot.Joints()
    try:
        result = robot.MoveL_Test(start, end_target.Pose(), 2.0)
    finally:
        robot.setJoints(start)

    if result != 0:
        pair_names = [
            f"{first.Name()} <-> {second.Name()}"
            for first, second in RDK.CollisionPairs()
        ]
        raise RuntimeError(
            f"{label}: MoveL_Test failed (code {result}); "
            f"current collision pairs: {pair_names}. "
            "Stop and adjust the target/path."
        )

    robot.MoveL(end_target, blocking=True)
    time.sleep(0.2)


def main():
    RDK = Robolink()

    left = get(RDK, "LeftArm", ITEM_TYPE_ROBOT)
    right = get(RDK, "RightArm", ITEM_TYPE_ROBOT)
    world = get(RDK, "ProjectWorld", ITEM_TYPE_FRAME)
    panel = get(RDK, "Slabstone", ITEM_TYPE_OBJECT)
    pick_frame = get(RDK, "SlabstonePickFrame", ITEM_TYPE_FRAME)
    left_tool = get(RDK, "LeftSuctionTCP", ITEM_TYPE_TOOL)
    right_tool = get(RDK, "RightSuctionTCP", ITEM_TYPE_TOOL)

    left_approach = get(RDK, "L_Approach", ITEM_TYPE_TARGET)
    right_approach = get(RDK, "R_Approach", ITEM_TYPE_TARGET)
    left_grasp = get(RDK, "L_Grasp", ITEM_TYPE_TARGET)
    right_grasp = get(RDK, "R_Grasp", ITEM_TYPE_TARGET)
    left_install = get(RDK, "L_Install", ITEM_TYPE_TARGET)
    right_install = get(RDK, "R_Install", ITEM_TYPE_TARGET)

    left.setPoseFrame(world)
    right.setPoseFrame(world)
    left.setPoseTool(left_tool)
    right.setPoseTool(right_tool)

    RDK.setCollisionActive(COLLISION_ON)

    # Restore Slabstone to its configured pickup state before any movement.
    panel.setParentStatic(pick_frame)
    panel.setPose(eye())

    # Exclude ONLY the intended panel/suction-pad-visual contact pairs
    # before any approach/grasp movement.
    for visual_name in ("LeftSuctionTCP_Visual", "RightSuctionTCP_Visual"):
        visual = get(RDK, visual_name, ITEM_TYPE_OBJECT)
        RDK.setCollisionActivePair(COLLISION_OFF, panel, visual)
        print(
            "Excluded collision pair: Slabstone <-> "
            + visual_name
        )

    print("Slabstone reset to pickup state.")
    print("Panel parent: " + panel.Parent().Name())
    print("Panel abs pos: " + str(panel.PoseAbs().Pos()))
    print("Pick frame abs pos: " + str(pick_frame.PoseAbs().Pos()))
    print("L_Grasp abs pos: " + str(left_grasp.PoseAbs().Pos()))
    print("R_Grasp abs pos: " + str(right_grasp.PoseAbs().Pos()))

    print("Starting dual-arm approach and grasp sequence.")
    print("Collision checking is enabled.")
    print("No .rdk file will be saved by this macro.")

    # A. Independent approach and grasp, one arm at a time (sequential).
    move_single(RDK, left, left_approach, "approach left")
    move_single(RDK, right, right_approach, "approach right")
    move_single(RDK, left, left_grasp, "grasp left")
    move_single(RDK, right, right_grasp, "grasp right")

    # B. Verify that both robots' active TCPs reached their grasp targets.
    # left.Pose()/right.Pose() return the active tool pose relative to the
    # active reference frame (ProjectWorld), which both robots already use.
    world_pose = world.PoseAbs()
    left_tcp_world = world_pose * left.Pose()
    right_tcp_world = world_pose * right.Pose()

    for label, tcp_world, target in (
        ("left", left_tcp_world, left_grasp),
        ("right", right_tcp_world, right_grasp),
    ):
        pose_error_mm = math.dist(
            tcp_world.Pos(),
            target.PoseAbs().Pos(),
        )

        print(
            f"{label.capitalize()} grasp-position error: "
            f"{pose_error_mm:.3f} mm"
        )

        if pose_error_mm > 5.0:
            pair_names = [
                f"{first.Name()} <-> {second.Name()}"
                for first, second in RDK.CollisionPairs()
            ]
            print(
                f"{label.capitalize()} grasp failure; "
                f"current collision pairs: {pair_names}"
            )
            raise RuntimeError(
                f"{label.capitalize()} TCP did not reach its grasp "
                f"target ({pose_error_mm:.3f} mm position error). "
                "Attachment was not attempted. Inspect robot movement, "
                "tool selection and target configuration."
            )

    # Check the real TCP-to-panel-origin distance before attachment.
    panel_distance_mm = math.dist(
        left_tcp_world.Pos(),
        panel.PoseAbs().Pos(),
    )

    print(
        "Left TCP to Slabstone origin distance: "
        f"{panel_distance_mm:.3f} mm"
    )
    print("Left TCP world pos: " + str(left_tcp_world.Pos()))
    print("Panel abs pos: " + str(panel.PoseAbs().Pos()))
    print(f"Panel distance: {panel_distance_mm:.3f} mm")

    if panel_distance_mm > 260.0:
        raise RuntimeError(
            "Slabstone is too far from LeftSuctionTCP "
            f"({panel_distance_mm:.3f} mm). "
            "Attachment was not attempted. Inspect the panel pose, "
            "LeftSuctionTCP and L_Grasp geometry."
        )

    # C. Attach only Slabstone while preserving its absolute pose.
    panel_pose_before = panel.PoseAbs()
    panel.setParentStatic(left_tool)

    if panel.Parent().item != left_tool.item:
        raise RuntimeError(
            "Attachment failed: Slabstone is not parented to "
            "LeftSuctionTCP."
        )

    panel_jump_mm = math.dist(
        panel_pose_before.Pos(),
        panel.PoseAbs().Pos(),
    )

    if panel_jump_mm > 0.1:
        raise RuntimeError(
            "Slabstone moved unexpectedly during attachment "
            f"({panel_jump_mm:.3f} mm position change). "
            "Stop and inspect the station hierarchy."
        )

    print(
        "Slabstone attached to LeftSuctionTCP "
        "without a position jump."
    )
    print(
        "Slabstone parent: "
        + panel.Parent().Name()
    )

    # D. Transport and installation positioning.
    # No validated synchronized path exists: the right wrist (link 3)
    # collides with the panel on any combined lift/sweep, and descending
    # near the install pose hits the upper wall volume. Use the validated
    # sequential plan instead: park the right arm at its approach target,
    # carry the panel with the left arm along the validated linear path,
    # then rejoin with the right arm along a validated joint path.
    move_single(RDK, right, right_approach, "park right")
    move_single_linear(RDK, left, left_install, "carry panel")
    move_single(RDK, right, right_install, "rejoin right")

    print("\nPick and cooperative transport completed.")
    print(
        "The panel remains attached to LeftSuctionTCP "
        "for the final adjustment macro."
    )
    print("No .rdk file was saved.")
    print(
        "Next: inspect both arms and the panel, then run "
        "run_dqn_adjustment.py with the baseline policy."
    )


if __name__ == "__main__":
    main()
