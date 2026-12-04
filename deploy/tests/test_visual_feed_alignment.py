"""Verify final measured alignment and axial insertion without any ROS connection."""

import math
import unittest
from unittest.mock import Mock, patch

import numpy as np
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from scipy.spatial.transform import Rotation as R

from deploy.run_task import ArmPolicyDeployNode, parse_args
from deploy.tests import test_visual_only as visual_only_tests
from deploy.visual_mouth_follow import VisualFollowConfig


class VisualFeedAlignmentTest(unittest.TestCase):
    def stationary_node(self, yaw_deg=0., lateral_m=0.):
        node = visual_only_tests.VisualOnlyTest().direct_node()
        spoon, _ = node.spoon_pose()
        node.mouth_axis = R.from_rotvec([0., 0., math.radians(yaw_deg)]).apply(node.mouth_axis)
        side = np.cross([0., 0., 1.], node.mouth_axis)
        node.live_mouth = spoon + node.mouth_axis * 0.06 + side * lateral_m
        node.follow_commands = False
        node.begin_tracking()
        return node

    def test_open_and_centered_spoon_cannot_feed_with_wrong_axis(self):
        for yaw in (-20., 5., 20.):
            with self.subTest(yaw=yaw):
                node = self.stationary_node(yaw_deg=yaw)
                for _ in range(35):
                    node.send_sample()
                    node.tick()
                self.assertTrue(node.visual_open)
                self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
                self.assertIsNone(node.visual_feed_axis)
                self.assertFalse(node.visual_feed_trajectory_sent)
                self.assertEqual(node.trajectories, [])

    def test_three_mm_lateral_offset_requires_centering_even_with_matching_axis(self):
        node = self.stationary_node(lateral_m=0.0032)
        for _ in range(35):
            node.send_sample()
            node.tick()
        spoon, quat = node.spoon_pose()
        angle, lateral = node.visual_axis_alignment(
            spoon, R.from_quat(quat[[1, 2, 3, 0]]), node.corrected_visual_mouth(), node.visual_mouth_axis,
        )
        self.assertLess(angle, math.radians(1.))
        self.assertGreater(lateral, 0.003)
        self.assertLess(lateral, node.visual_follow_config.align_tolerance)
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        self.assertEqual(node.trajectories, [])

    def test_latest_visual_axis_blocks_feed_when_smoothed_axis_lags_head_turn(self):
        node = self.stationary_node()
        node.send_sample()
        node.tick()
        node.visual_follow_config.filter_alpha = 0.  # Isolate lagging tracking orientation.
        turned = R.from_rotvec([0., 0., math.radians(6.)]).apply(node.mouth_axis)
        for _ in range(35):
            node.send_sample(axis=turned)
            node.tick()
        spoon, quat = node.spoon_pose()
        rot = R.from_quat(quat[[1, 2, 3, 0]])
        tracked_error, _ = node.visual_axis_alignment(spoon, rot, node.live_mouth, node.visual_mouth_axis)
        latest_error, _ = node.visual_axis_alignment(spoon, rot, node.live_mouth, node.visual_raw_axis)
        self.assertLess(tracked_error, math.radians(1.))
        self.assertGreater(latest_error, math.radians(5.))
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        self.assertEqual(node.trajectories, [])

    def test_repeated_timer_ticks_cannot_confirm_alignment_from_one_visual_frame(self):
        node = self.stationary_node()
        node.send_sample()
        for _ in range(10):
            node.tick()
        self.assertGreaterEqual(node.visual_aligned_steps, 5)
        self.assertEqual(node.visual_align_samples, 1)
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        for _ in range(15):
            node.send_sample()
            node.tick()
            if node.fsm_state == 'VISUAL_FEED':
                break
        self.assertEqual(node.fsm_state, 'VISUAL_FEED')
        self.assertGreaterEqual(node.visual_align_samples, 3)
        self.assertGreaterEqual(
            (node.now_ns - node.visual_align_since_ns) * 1e-9,
            node.visual_follow_config.feed_align_hold_s,
        )

    def test_opening_and_alignment_confirm_in_parallel_on_fresh_frames(self):
        node = self.stationary_node()
        cfg = node.visual_follow_config
        cfg.open_hold_s = cfg.feed_align_hold_s = 0.20
        for _ in range(10):
            node.send_sample(gap_mm=5.)
            self.send_wrist_head(node, node.live_mouth, gap_mm=5.)
            node.tick()
        first_open = node.now_ns
        for _ in range(12):
            self.send_wrist_head(node, node.live_mouth, gap_mm=15.)
            node.tick()
            if node.fsm_state == 'VISUAL_FEED':
                break
        self.assertEqual(node.fsm_state, 'VISUAL_FEED')
        elapsed = (node.now_ns - first_open) * 1e-9
        self.assertGreaterEqual(elapsed, 0.20)
        self.assertLess(elapsed, 0.30)
        self.assertGreaterEqual(node.visual_align_samples, 3)

    def test_wrist_finishes_alignment_before_feed_and_remains_free(self):
        node = self.stationary_node(yaw_deg=20.)
        node.follow_commands = True
        states = []
        for _ in range(400):
            node.send_sample()
            node.tick()
            states.append(node.fsm_state)
            if node.fsm_state == 'VISUAL_FEED':
                break
        self.assertIn('VISUAL_TRACK', states)
        self.assertEqual(node.fsm_state, 'VISUAL_FEED', node.logger.mock_calls[-5:])
        spoon, quat = node.spoon_pose()
        rot = R.from_quat(quat[[1, 2, 3, 0]])
        angle, lateral = node.visual_axis_alignment(spoon, rot, node.visual_feed_mouth, node.visual_feed_axis)
        self.assertLessEqual(angle, math.radians(1.))
        self.assertLessEqual(lateral, 0.002)
        self.assertLess((node.level_spoon_rotation(node.visual_feed_axis) * rot.inv()).magnitude(), math.radians(1.))
        self.assertAlmostEqual(node.ik.lower_limits[4], -2. * math.pi)
        self.assertAlmostEqual(node.ik.upper_limits[4], 2. * math.pi)

    def test_small_accepted_lateral_error_does_not_make_insertion_oblique(self):
        node = visual_only_tests.VisualOnlyTest().direct_node()
        node.live_mouth += np.cross([0., 0., 1.], node.mouth_axis) * 0.0015
        node.follow_commands = False  # Retain a known, acceptable centering error.
        node.reach_feeding()
        start = node.visual_feed_start_spoon.copy()
        axis = node.visual_feed_axis.copy()
        target = node.visual_feed_target()
        travel = target - start
        self.assertLess(np.linalg.norm(travel - float(travel @ axis) * axis), 1e-7)
        self.assertAlmostEqual(float((target - node.visual_feed_mouth) @ axis), node.visual_feed_insert_depth)
        self.assertAlmostEqual(target[2], start[2])
        self.assertGreater(np.linalg.norm(np.cross(start - node.visual_feed_mouth, axis)), 0.0001)
        node.tick()  # Locked feed is valid even without another visible mouth frame.
        self.assertTrue(node.visual_feed_trajectory_sent)
        self.assertEqual(len(node.trajectories), 1)
        ros_frame = R.from_rotvec([0., 0., math.pi])
        locked_rot = R.from_quat(node.visual_feed_quat[[1, 2, 3, 0]])
        for point in node.trajectories[0].points:
            pos, rot = node.ik.fk(np.asarray(point.positions))
            actual_rot = ros_frame * rot
            spoon = ros_frame.apply(pos) + actual_rot.apply(node.SPOON_OFFSET)
            delta = spoon - start
            self.assertLess(np.linalg.norm(delta - float(delta @ axis) * axis), 0.0002)
            self.assertLess((locked_rot * actual_rot.inv()).magnitude(), math.radians(0.05))

    def test_alignment_is_rechecked_before_dispatch_and_drift_returns_to_tracking(self):
        for drift in ('angle', 'position', 'velocity'):
            with self.subTest(drift=drift):
                node = visual_only_tests.VisualOnlyTest().direct_node()
                node.reach_feeding()
                spoon, quat = node.spoon_pose()
                rot = R.from_quat(quat[[1, 2, 3, 0]])
                if drift == 'angle':
                    rot = R.from_rotvec([0., 0., math.radians(5.)]) * rot
                elif drift == 'position':
                    spoon += np.cross([0., 0., 1.], node.visual_feed_axis) * 0.004
                else:
                    node.current_joint_vel[0] = 0.04
                ee = spoon - rot.apply(node.SPOON_OFFSET)
                node.lookup_ee_pose = Mock(return_value=(ee, rot.as_quat()[[3, 0, 1, 2]]))
                node.tick()
                self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
                self.assertFalse(node.visual_feed_trajectory_sent)
                self.assertFalse(node.safety_strengthen_active)
                self.assertFalse(node.reset_started)
                self.assertEqual(node.trajectories, [])

    def test_invalid_final_alignment_settings_are_rejected(self):
        node = self.stationary_node()
        for key, values in (
            ('VISUAL_FEED_AXIS_TOL_DEG', (0., 5.01, float('nan'))),
            ('VISUAL_FEED_LATERAL_TOL_M', (0., 0.0081, float('inf'))),
            ('VISUAL_FEED_ALIGN_HOLD_S', (0., 2.01, float('nan'))),
        ):
            for value in values:
                with self.subTest(key=key, value=value), patch.object(ArmPolicyDeployNode, key, value):
                    with self.assertRaises(ValueError):
                        VisualFollowConfig.from_args(node.args, ArmPolicyDeployNode)

    @staticmethod
    def wrist_head_messages(node, mouth, gap_mm):
        head = PoseStamped()
        head.header.frame_id = 'base_link'
        head.header.stamp.sec, head.header.stamp.nanosec = divmod(node.now_ns, 1_000_000_000)
        head.pose.position.x, head.pose.position.y, head.pose.position.z = map(float, mouth - [0., 0.06, 0.])
        head.pose.orientation.w = 1.
        opening = Vector3Stamped()
        opening.header.stamp = head.header.stamp
        opening.vector.y = gap_mm / 1000.
        return head, opening

    @classmethod
    def send_wrist_head(cls, node, mouth, *, gap_mm):
        head, opening = cls.wrist_head_messages(node, mouth, gap_mm)
        node.visual_head_pose_callback(head)
        node.visual_head_opening_callback(opening)

    def test_approach_speed_and_early_lock_keep_the_spoon_on_target_when_depth_drops(self):
        for near in (False, True):
            with self.subTest(near=near):
                node = self.stationary_node()
                cfg = node.visual_follow_config
                cfg.track_speed = 0.10
                node.live_mouth += node.mouth_axis * (0.03 if near else 0.18)
                with patch.object(node.ik, 'joint_target_from_spoon_error',
                                  wraps=node.ik.joint_target_from_spoon_error) as ik:
                    for _ in range(10):
                        node.send_sample(gap_mm=5.)
                        self.send_wrist_head(node, node.live_mouth, gap_mm=5.)
                        node.tick()
                    limit = cfg.align_speed if near else cfg.track_speed
                    self.assertAlmostEqual(ik.call_args.args[5], limit * node.args.min_trajectory_duration)
                    self.assertEqual(node.visual_alignment_target is not None, near)
                if near:
                    for shift in (0.035, 0.07, 0.075):
                        for _ in range(7):
                            node.send_sample(gap_mm=35., position=node.live_mouth - shift * node.mouth_axis)
                            self.send_wrist_head(node, node.live_mouth, gap_mm=5.)
                            node.tick()
                    np.testing.assert_allclose(node.mouth_pos, node.live_mouth, atol=1e-7)
                    self.assertFalse(node.visual_holding)
                    self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
                    self.assertFalse(node.visual_feed_trajectory_sent)

    def test_locked_target_recovers_approach_speed_only_with_axial_clearance_and_fresh_head(self):
        node = self.stationary_node()
        cfg = node.visual_follow_config
        cfg.track_speed = 0.10
        for _ in range(10):
            node.send_sample(gap_mm=5.)
            self.send_wrist_head(node, node.live_mouth, gap_mm=5.)
            node.tick()
        self.assertIsNotNone(node.visual_head_reference)
        ee_pos, quat = node.lookup_ee_pose()
        forward = node.visual_alignment_target.axis
        sideways = np.cross([0., 0., 1.], forward)
        for direction, fresh, speed in ((-forward, True, cfg.track_speed),
                                        (sideways, True, cfg.align_speed),
                                        (-forward, False, cfg.align_speed)):
            with (self.subTest(direction=direction, fresh=fresh),
                  patch.object(node, 'lookup_ee_pose', return_value=(ee_pos + 0.15 * direction, quat)),
                  patch.object(node.ik, 'joint_target_from_spoon_error',
                               wraps=node.ik.joint_target_from_spoon_error) as ik):
                if fresh:
                    self.send_wrist_head(node, node.live_mouth, gap_mm=5.)
                else:
                    node.now_ns += 500_000_000
                node.tick()
                self.assertAlmostEqual(ik.call_args.args[5], speed * node.args.min_trajectory_duration)

    def test_wrist_head_motion_must_be_confirmed_before_relocking(self):
        node = self.stationary_node()
        mouth = node.live_mouth.copy()
        for _ in range(10):
            node.send_sample(gap_mm=5.)
            self.send_wrist_head(node, mouth, gap_mm=5.)
            node.tick()
        self.assertIsNotNone(node.visual_head_reference)
        moved = mouth + [0., 0., 0.025]
        for _ in range(4):
            self.send_wrist_head(node, moved, gap_mm=15.)
            node.tick()
        np.testing.assert_allclose(node.mouth_pos, mouth, atol=1e-7)
        for _ in range(8):
            self.send_wrist_head(node, moved, gap_mm=5.)
            node.tick()
        np.testing.assert_allclose(node.mouth_pos, moved, atol=1e-7)
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        self.assertFalse(node.visual_holding)

    def test_verified_wrist_opening_can_start_feed_with_mouth_center_occluded(self):
        node = self.stationary_node()
        for _ in range(10):
            node.send_sample(gap_mm=5.)
            self.send_wrist_head(node, node.live_mouth, gap_mm=5.)
            node.tick()
        for _ in range(35):
            self.send_wrist_head(node, node.live_mouth, gap_mm=15.)
            node.tick()
            if node.visual_feed_trajectory_sent:
                break
        self.assertTrue(node.visual_feed_trajectory_sent)
        self.assertEqual(node.visual_open_source, 'head')
        np.testing.assert_allclose(node.visual_feed_mouth, node.live_mouth, atol=1e-7)

    def test_visible_waiting_point_handles_occlusion_before_fixed_waiting_distance(self):
        with patch('sys.argv', ['run_task.py']):
            args, _ = parse_args()
        for scenario in ('visible', 'fixed', 'opening_lost'):
            with self.subTest(scenario=scenario):
                node = self.stationary_node(lateral_m=0.02)
                cfg = node.visual_follow_config
                cfg.standoff = args.follow_standoff
                cfg.insert_depth = ArmPolicyDeployNode.VISUAL_INSERT_DEPTH_M
                node.live_mouth += node.mouth_axis * 0.09
                node.follow_commands = True
                if scenario == 'fixed':
                    node.capture_visible_alignment_distance = Mock()
                for _ in range(300):
                    spoon, _ = node.spoon_pose()
                    distance = float((node.live_mouth - spoon) @ node.mouth_axis)
                    opening_lost = scenario == 'opening_lost' and node.visual_alignment_standoff is not None
                    if distance >= 0.12 and not opening_lost:
                        node.send_sample(gap_mm=15.)
                        self.send_wrist_head(node, node.live_mouth, gap_mm=15.)
                    else:
                        node.send_sample(gap_mm=45., position=node.live_mouth - node.mouth_axis * 0.03)
                        head, _ = self.wrist_head_messages(node, node.live_mouth, 0.)
                        node.visual_head_pose_callback(head)
                    node.tick()
                    if node.visual_feed_trajectory_sent:
                        break
                should_feed = scenario == 'visible'
                self.assertEqual(node.visual_feed_trajectory_sent, should_feed)
                if should_feed:
                    start = node.visual_feed_start_spoon
                    mouth = node.visual_feed_mouth
                    axis = node.visual_feed_axis
                    self.assertGreater(float((mouth - start) @ axis), 0.12)
                    self.assertAlmostEqual(float((node.visual_feed_target() - mouth) @ axis), -0.008)
                    self.assertEqual(len(node.trajectories), 1)
                else:
                    if scenario == 'opening_lost':
                        self.assertIsNotNone(node.visual_alignment_standoff)
                    spoon, _ = node.spoon_pose()
                    standoff = node.visual_alignment_standoff or cfg.standoff
                    self.assertLess(np.linalg.norm(spoon - (node.live_mouth - node.mouth_axis * standoff)), 0.003)
                    self.assertEqual(node.trajectories, [])

    def test_default_feed_locks_lower_height_and_uses_relaxed_opening_and_slower_motion(self):
        with patch('sys.argv', ['run_task.py']):
            args, _ = parse_args()
        node = self.stationary_node()
        node.visual_follow_config = VisualFollowConfig.from_args(args, ArmPolicyDeployNode)
        spoon, _ = node.spoon_pose()
        node.live_mouth = spoon + node.mouth_axis * args.follow_standoff
        node.follow_commands = True
        for _ in range(105):
            node.send_sample(gap_mm=7.)
            self.send_wrist_head(node, node.live_mouth, gap_mm=7.)
            node.tick()
        self.assertFalse(node.visual_feed_trajectory_sent)
        self.assertAlmostEqual(node.spoon_pose()[0][2], node.live_mouth[2] - 0.02, delta=0.002)
        with patch.object(node, 'plan_spoon_linear_trajectory', wraps=node.plan_spoon_linear_trajectory) as plan:
            for _ in range(45):
                node.send_sample(gap_mm=9.)
                self.send_wrist_head(node, node.live_mouth, gap_mm=9.)
                node.tick()
                if node.visual_feed_trajectory_sent:
                    break
            self.assertTrue(node.visual_feed_trajectory_sent)
            plan.assert_called_once()
            self.assertAlmostEqual(plan.call_args.args[4], 0.025)
        self.assertAlmostEqual(node.visual_feed_mouth[2], node.live_mouth[2] - 0.02, delta=1e-7)
        self.assertAlmostEqual(node.visual_feed_target()[2], node.visual_feed_height)
        self.assertAlmostEqual(node.visual_feed_height, node.live_mouth[2] - 0.02, delta=0.002)

    def test_delayed_head_and_opening_messages_still_confirm_and_dispatch_feed(self):
        for delayed in ('head', 'opening'):
            with self.subTest(delayed=delayed):
                node = self.stationary_node()
                previous = None
                for tick in range(55):
                    if tick < 10:
                        node.send_sample(gap_mm=5.)
                    head, opening = self.wrist_head_messages(node, node.live_mouth, 5. if tick < 10 else 15.)
                    if delayed == 'head':
                        node.visual_head_opening_callback(opening)
                        if previous is not None:
                            node.visual_head_pose_callback(previous)
                        previous = head
                    else:
                        node.visual_head_pose_callback(head)
                        if previous is not None:
                            node.visual_head_opening_callback(previous)
                        previous = opening
                    node.tick()
                    if node.visual_feed_trajectory_sent:
                        break
                self.assertIsNotNone(node.visual_head_reference)
                self.assertTrue(node.visual_feed_trajectory_sent)
                self.assertEqual(node.visual_open_source, 'head')

    def test_small_head_movement_that_blocks_verified_opening_realigns_before_feeding(self):
        node = self.stationary_node()
        node.live_mouth += node.mouth_axis * 0.035
        for _ in range(10):
            node.send_sample(gap_mm=5.)
            self.send_wrist_head(node, node.live_mouth, gap_mm=5.)
            node.tick()
        moved = node.live_mouth + [0., 0., 0.016]
        for _ in range(12):
            self.send_wrist_head(node, moved, gap_mm=5.)
            node.tick()
        np.testing.assert_allclose(node.mouth_pos, node.live_mouth, atol=1e-7)
        for _ in range(12):
            self.send_wrist_head(node, moved, gap_mm=15.)
            node.tick()
        np.testing.assert_allclose(node.mouth_pos, moved, atol=1e-7)
        self.assertFalse(node.visual_feed_trajectory_sent, 'The spoon still needs to align to the new target')
        self.assertGreater(np.linalg.norm(node.last_spoon - (moved - node.mouth_axis * 0.06)),
                           node.visual_follow_config.align_tolerance)
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        node.follow_commands = True
        for _ in range(200):
            self.send_wrist_head(node, moved, gap_mm=15.)
            node.tick()
            if node.visual_feed_trajectory_sent:
                break
        self.assertTrue(node.visual_feed_trajectory_sent)
        np.testing.assert_allclose(node.visual_feed_mouth, moved, atol=1e-7)

    def dispatched_locked_feed(self, *, insert_depth=-0.008):
        node = self.stationary_node()
        node.visual_follow_config.standoff = 0.15
        node.visual_follow_config.insert_depth = insert_depth
        node.live_mouth += node.mouth_axis * 0.09
        for _ in range(35):
            node.send_sample()
            self.send_wrist_head(node, node.live_mouth, gap_mm=15.)
            node.tick()
            if node.visual_feed_trajectory_sent:
                break
        self.assertTrue(node.visual_feed_trajectory_sent)
        return node

    def joint_feedback_around_final_lock(self, node):
        feed = node.trajectories[0]
        depths = []
        for point in feed.points:
            node.current_joint_pos = np.asarray(point.positions)
            spoon, _ = node.spoon_pose()
            depths.append(float((spoon - node.visual_feed_mouth) @ node.visual_feed_axis))
        first_locked = np.flatnonzero(np.asarray(depths) >= -0.051)[0]
        self.assertGreater(first_locked, 0)
        self.assertGreater(depths[first_locked - 1], -0.058)
        return (np.asarray(feed.points[first_locked - 1].positions),
                np.asarray(feed.points[first_locked].positions))

    def test_confirmed_head_motion_just_before_minus_51_mm_replaces_feed_with_alignment(self):
        node = self.dispatched_locked_feed()
        node.current_joint_pos, _ = self.joint_feedback_around_final_lock(node)
        moved = node.live_mouth + [0., 0., 0.025]
        commands_before_relock = len(node.commands)
        for _ in range(10):
            self.send_wrist_head(node, moved, gap_mm=5.)
            node.tick()
            if node.fsm_state == 'VISUAL_TRACK':
                break
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        self.assertFalse(node.success_withdraw_trajectory_sent)
        self.assertFalse(node.reset_started)
        self.assertFalse(node.visual_feed_trajectory_sent)
        self.assertFalse(node.visual_feed_trajectory_planned)
        self.assertEqual(node.visual_open_samples, 0)
        self.assertEqual(len(node.trajectories), 1)
        self.assertEqual(len(node.commands), commands_before_relock + 1)
        step = node.commands[-1] - node.current_joint_pos
        self.assertGreater(np.linalg.norm(step), 0.)
        self.assertLessEqual(np.max(np.abs(step)), node.args.max_joint_step + 1e-9)
        np.testing.assert_allclose(node.mouth_pos, moved, atol=1e-7)
        waiting_point = moved - node.visual_alignment_target.axis * node.visual_follow_config.standoff
        previous_error = np.linalg.norm(node.spoon_pose()[0] - waiting_point)
        with patch.object(node, 'current_joint_pos', node.commands[-1]):
            self.assertLess(np.linalg.norm(node.spoon_pose()[0] - waiting_point), previous_error)

        node.follow_commands = True
        for _ in range(240):
            self.send_wrist_head(node, moved, gap_mm=15.)
            node.tick()
            if node.visual_feed_trajectory_sent:
                break
        self.assertTrue(node.visual_feed_trajectory_sent)
        self.assertEqual(len(node.trajectories), 2)
        np.testing.assert_allclose(node.visual_feed_mouth, moved, atol=1e-7)

    def test_relock_holds_if_new_mouth_plane_has_passed_the_spoon(self):
        node = self.dispatched_locked_feed()
        node.current_joint_pos, _ = self.joint_feedback_around_final_lock(node)
        position = node.current_joint_pos.copy()
        moved = node.live_mouth - node.visual_feed_axis * 0.07
        commands_before_relock = len(node.commands)
        for _ in range(10):
            self.send_wrist_head(node, moved, gap_mm=15.)
            node.tick()
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        self.assertTrue(node.visual_holding)
        self.assertFalse(node.visual_feed_trajectory_sent)
        self.assertEqual(node.visual_open_samples, 0)
        self.assertEqual(len(node.trajectories), 1)
        self.assertEqual(len(node.commands), commands_before_relock + 1)
        np.testing.assert_array_equal(node.commands[-1], position)

    def test_occluded_mouth_and_unconfirmed_head_motion_keep_feeding_before_minus_51_mm(self):
        node = self.dispatched_locked_feed()
        node.current_joint_pos, _ = self.joint_feedback_around_final_lock(node)
        target = node.visual_feed_target().copy()
        for tick in range(12):
            node.send_sample(gap_mm=45., position=node.live_mouth - node.mouth_axis * 0.09)
            if tick == 0:
                self.send_wrist_head(node, node.live_mouth + [0., 0., 0.025], gap_mm=5.)
            elif tick >= 3:
                self.send_wrist_head(node, node.live_mouth + [0., 0., 0.010], gap_mm=5.)
            node.tick()
        self.assertTrue(node.visual_pose_rejected)
        self.assertFalse(node.visual_feed_final_lock)
        self.assertIsNone(node.confirmed_visual_relock())
        self.assertEqual(node.fsm_state, 'VISUAL_FEED')
        self.assertEqual(len(node.trajectories), 1)
        np.testing.assert_array_equal(node.visual_feed_target(), target)

    def test_head_motion_after_minus_51_mm_keeps_target_for_normal_withdrawal(self):
        node = self.dispatched_locked_feed(insert_depth=0.005)
        feed = node.trajectories[0]
        target = node.visual_feed_target().copy()
        axis = node.visual_feed_axis.copy()
        early_joints, node.current_joint_pos = self.joint_feedback_around_final_lock(node)
        moved = node.live_mouth + [0., 0., 0.022]
        for _ in range(10):
            self.send_wrist_head(node, moved, gap_mm=5.)
            node.tick()
        self.assertTrue(node.visual_feed_final_lock)
        self.assertIsNotNone(node.confirmed_visual_relock())
        self.assertEqual(node.fsm_state, 'VISUAL_FEED')
        self.assertEqual(len(node.trajectories), 1)
        np.testing.assert_array_equal(node.visual_feed_target(), target)

        node.current_joint_pos = early_joints
        node.tick()
        self.assertEqual(node.fsm_state, 'VISUAL_FEED')
        self.assertEqual(len(node.trajectories), 1)

        node.current_joint_pos = np.asarray(feed.points[-1].positions)
        for _ in range(node.SUCCESS_HOLD_STEPS_AFTER_REACHED + 12):
            self.send_wrist_head(node, moved, gap_mm=5.)
            node.tick()
            if node.success_withdraw_trajectory_sent:
                break
        self.assertTrue(node.success_withdraw_trajectory_sent)
        self.assertEqual(node.fsm_state, 'SUCCESS_WITHDRAW')
        self.assertEqual(len(node.trajectories), 2)
        np.testing.assert_allclose(node.success_withdraw_direction, -axis, atol=1e-7)
        node.current_joint_pos = np.asarray(node.trajectories[-1].points[-1].positions)
        for _ in range(node.SUCCESS_WITHDRAW_STABLE_STEPS + 2):
            node.tick()
        self.assertTrue(node.reset_started)
        self.assertEqual(node.episode_stop_reason, 'SUCCESS')


class WristCameraDepthTest(unittest.TestCase):
    @staticmethod
    def camera_model():
        import pyrealsense2 as rs
        from deploy.dual_camera_face_pose import FacePosePublisher

        intrinsics = rs.intrinsics()
        intrinsics.width, intrinsics.height = 640, 480
        intrinsics.ppx, intrinsics.ppy = 320., 240.
        intrinsics.fx = intrinsics.fy = 400.
        camera = object.__new__(FacePosePublisher)
        camera.intr, camera.depth_scale = intrinsics, 0.0001
        camera.TOP_LIP_IDX, camera.BOTTOM_LIP_IDX = 13, 14
        return camera

    def test_verified_opening_uses_visible_lip_surfaces_when_inner_pixels_have_bad_depth(self):
        camera = self.camera_model()
        depth = np.full((480, 640), 3000, dtype=np.uint16)
        pixels = {
            33: (250, 180), 263: (390, 180), 1: (320, 220),
            37: (306, 245), 0: (320, 245), 267: (334, 245),
            84: (306, 275), 17: (320, 275), 314: (334, 275),
            13: (320, 249), 14: (320, 271),
        }
        depth[249, 320] = 0
        depth[260, 320] = 2200
        depth[271, 320] = 2200
        head = camera.upper_face_pose(depth, pixels, lambda pixel: pixel)
        self.assertIsNotNone(head)
        np.testing.assert_allclose(head[0], [0., -0.045, 0.30], atol=1e-7)
        separation, reason = camera.verified_lip_separation(depth, pixels.__getitem__, head)
        self.assertEqual(reason, '')
        self.assertAlmostEqual(np.linalg.norm(separation) * 1000., 16.5, places=4)
        pixels[14] = pixels[13]
        separation, _ = camera.verified_lip_separation(depth, pixels.__getitem__, head)
        np.testing.assert_array_equal(separation, np.zeros(3))
        depth[273:278, 303:337] = 2200
        separation, _ = camera.verified_lip_separation(depth, pixels.__getitem__, head)
        self.assertIsNone(separation)

    def partially_occluded_aperture(self):
        camera = self.camera_model()
        depth = np.full((480, 640), 3000, dtype=np.uint16)
        rgb = np.full((480, 640, 3), 170, dtype=np.uint8)
        depth[240:282, 280:360] = 0
        depth[244:249, 280:360] = 3000  # Visible tissue above the aperture.
        depth[240:279, 315:325] = 2500  # Foreground across the middle of the lips.
        rgb[249:272, 280:360] = 44
        pixels = {
            33: (250, 180), 263: (390, 180), 1: (320, 220),
            37: (306, 239), 0: (320, 239), 267: (334, 239),
            84: (306, 279), 17: (320, 279), 314: (334, 279),
        }
        for (upper, lower), x in zip(camera.INNER_LIP_SECTIONS, (288, 296, 306, 320, 334, 344, 352)):
            pixels[upper] = (x, 249)
            pixels[lower] = (x, 271)
        head = camera.upper_face_pose(depth, pixels, lambda pixel: pixel)
        self.assertIsNotNone(head)
        return camera, rgb, depth, pixels, head

    def test_visible_aperture_dispatches_feed_when_the_spoon_blocks_lip_depth(self):
        camera, rgb, depth, pixels, head = self.partially_occluded_aperture()
        verified, _ = camera.verified_lip_separation(depth, pixels.__getitem__, head)
        self.assertIsNone(verified)
        separation = camera.visible_rgb_lip_separation(rgb, depth, pixels.__getitem__, head)
        self.assertIsNotNone(separation)
        gap_mm = float(np.linalg.norm(separation) * 1000.)
        self.assertAlmostEqual(gap_mm, 16.5, places=4)

        node = VisualFeedAlignmentTest().stationary_node()
        for _ in range(10):
            node.send_sample(gap_mm=5.)
            VisualFeedAlignmentTest.send_wrist_head(node, node.live_mouth, gap_mm=5.)
            node.tick()
        for _ in range(40):
            node.send_sample(gap_mm=40., position=node.live_mouth - node.mouth_axis * 0.03)
            VisualFeedAlignmentTest.send_wrist_head(node, node.live_mouth, gap_mm=gap_mm)
            node.tick()
            if node.visual_feed_trajectory_sent:
                break
        self.assertTrue(node.visual_feed_trajectory_sent)
        self.assertEqual(len(node.trajectories), 1)
        np.testing.assert_allclose(node.visual_feed_mouth, node.live_mouth, atol=1e-7)

    def test_rgb_opening_requires_more_than_landmarks_that_look_open(self):
        camera, rgb, depth, pixels, head = self.partially_occluded_aperture()
        self.assertIsNone(camera.visible_rgb_lip_separation(np.full_like(rgb, 170), depth, pixels.__getitem__, head))
        front = depth.copy()
        front[240:279, 280:360] = 2500
        self.assertIsNone(camera.visible_rgb_lip_separation(rgb, front, pixels.__getitem__, head))
        front = depth.copy()
        front[249:272, 280:360] = 2800
        self.assertIsNone(camera.visible_rgb_lip_separation(rgb, front, pixels.__getitem__, head))
        for upper, lower in camera.INNER_LIP_SECTIONS:
            pixels[lower] = pixels[upper]
        self.assertIsNone(camera.visible_rgb_lip_separation(rgb, depth, pixels.__getitem__, head))

    def test_camera_startup_opens_only_the_wrist_device_by_default(self):
        from deploy import dual_camera_face_pose

        with (patch.object(dual_camera_face_pose, 'FacePosePublisher') as camera,
              patch.object(dual_camera_face_pose, 'MultiThreadedExecutor'),
              patch.object(dual_camera_face_pose, 'rclpy') as ros,
              patch.object(dual_camera_face_pose.cv2, 'destroyAllWindows')):
            ros.ok.return_value = False
            dual_camera_face_pose.main([])
        camera.assert_called_once()
        self.assertEqual(camera.call_args.kwargs['camera_frame_id'], 'wrist_cam_optical_frame')


if __name__ == '__main__':
    unittest.main()
