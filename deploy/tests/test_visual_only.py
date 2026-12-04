"""Exercise visual control and policy timing without a robot connection."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from control_msgs.msg import JointTrajectoryControllerState
from scipy.spatial.transform import Rotation

from deploy.run_task import ArmPolicyDeployNode, parse_args
from deploy.tests.test_visual_mouth_follow import HybridNode
from python.utils.control_timing_recorder import ControlTimingRecorder
from python.utils.joint_angle_recorder import JointAngleRecorder
from python.utils.mouth_spoon_pose_recorder import MouthSpoonPoseRecorder


class VisualOnlyTest(unittest.TestCase):
    def direct_node(self, dry_run=False):
        node = HybridNode(dry_run=dry_run)
        node.visual_only_mode = True
        node.visual_follow_enabled = True
        node.policy = node.safety_policy = None
        node.rule_safety_enabled = node.learned_safety_enabled = False
        node.wrist_wrench_policy_obs = np.zeros(6)
        node.target_received = False
        node.mouth_pos = node.fixed_mouth_axis = node.mouth_quat_wxyz = None
        node.episode_start_time_ns = None
        return node

    @staticmethod
    def add_timing_policy(node):
        node.timing_policy = Mock()
        node.timing_policy.act.return_value = np.full(6, 1000.0)
        node.previous_timing_action = np.zeros(6)
        node.args.action_limit = 3.0
        node.args.action_scale_arm = 0.008
        node.args.max_rotation_step = 0.042

    def test_code_switch_loads_only_the_timing_actor_and_enables_visual_subscriptions(self):
        node = HybridNode()
        node.VISUAL_ONLY_MODE = True
        # Also override an enabled rule layer: pure visual mode uses no safety actor/rules.
        node.RULE_SAFETY_ENABLED = True
        node.create_subscription = Mock()
        args = SimpleNamespace(model_path='arm.pt', device='cpu', policy_backend='torchscript')
        with patch('deploy.run_task.HarlArmPolicy') as policy_class:
            node.load_control_policies(args)
            node.init_visual_follow(node.args)
            policy_class.assert_called_once_with('arm.pt', obs_dim=node.ARM_POLICY_OBS_DIM,
                                                  device='cpu', backend='torchscript')
            self.assertIs(node.timing_policy, policy_class.return_value)
        self.assertIsNone(node.policy)
        self.assertIsNone(node.safety_policy)
        self.assertFalse(node.learned_safety_enabled)
        self.assertFalse(node.rule_safety_enabled)
        self.assertTrue(node.visual_follow_enabled)
        self.assertFalse(node.args.visual_follow_after_fixed)
        topics = [call.args[1] for call in node.create_subscription.call_args_list]
        self.assertEqual(topics, [
            '/mouth_pose', '/mouth_opening', '/wrist_head_pose', '/wrist_face_pose_node/verified_mouth_opening',
        ])

    def test_visual_timing_records_arm_inference_with_identical_motion_commands(self):
        baseline = self.direct_node()
        timed = self.direct_node()
        self.add_timing_policy(timed)

        with TemporaryDirectory() as directory:
            recorder = ControlTimingRecorder(Path(directory))
            timed.control_timing_recorder = recorder
            for node in (baseline, timed):
                node.follow_commands = False
                node.live_mouth += [0., 0., 0.02]
                node.tick()
                for _ in range(7):
                    node.send_sample(gap_mm=5.)
                    node.tick()
            np.testing.assert_array_equal(timed.commands, baseline.commands)
            self.assertGreater(len(timed.commands), 1)
            self.assertEqual(timed.timing_policy.act.call_count, 7)
            obs_calls = timed.timing_policy.act.call_args_list
            self.assertEqual(obs_calls[0].args[0].shape, (timed.ARM_POLICY_OBS_DIM,))
            np.testing.assert_array_equal(obs_calls[1].args[0][46:52], np.full(6, 3.0))
            np.testing.assert_array_equal(timed.previous_arm_action, np.zeros(6))

            timed.stop_episode('TIMEOUT', 'test end', timed.last_spoon)
            self.assertTrue(recorder.png_path.is_file())
            self.assertRegex(recorder.png_path.name, r'^control_timing_\d{8}_\d{6}_\d{6}\.png$')
            with recorder.csv_path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row['operation'] for row in rows}, {'arm_policy'})
            self.assertEqual(len(rows), 7)
            self.assertEqual(rows[0]['interval_ms'], '')
            self.assertGreater(float(rows[1]['interval_ms']), 0.)

    def test_measured_pose_plot_uses_feedback_and_marks_missing_mouth_samples(self):
        node = self.direct_node()
        node.VISUAL_TARGET_OFFSET_M = (0., 0., -0.02)
        node.visual_follow_config.target_offset = node.VISUAL_TARGET_OFFSET_M
        msg = JointTrajectoryControllerState()
        msg.joint_names = list(node.JOINT_NAMES)
        start_ns = node.now_ns
        with (TemporaryDirectory() as directory,
              patch('python.utils.mouth_spoon_pose_recorder.perf_counter_ns', lambda: node.now_ns),
              patch('python.utils.joint_angle_recorder.perf_counter_ns', lambda: node.now_ns)):
            path = Path(directory)
            joint = node.joint_angle_recorder = JointAngleRecorder(
                path, node.JOINT_NAMES, node.control_period, 'motion', start_ns=start_ns,
            )
            poses = node.mouth_spoon_pose_recorder = MouthSpoonPoseRecorder(
                path, start_ns=start_ns, sample_period_s=node.control_period,
            )
            del node.save_joint_angle_curve
            node.begin_tracking()
            mouth, _ = node.send_sample()
            node.tick()
            self.assertAlmostEqual(node.mouth_pos[2], node.live_mouth[2] - 0.02)
            expected_spoon, expected_spoon_quat = node.spoon_pose()
            msg.feedback.positions = node.current_joint_pos.tolist()
            msg.feedback.velocities = node.current_joint_vel.tolist()
            node.joint_state_callback(msg)
            node.now_ns += 500_000_000
            node.fsm_state = 'RESET'
            node.joint_state_callback(msg)
            node.save_run_curves()
            self.assertIsNone(poses.sample_time_ns())
            self.assertTrue(poses.png_path.is_file())
            self.assertRegex(poses.png_path.name, r'^mouth_spoon_pose_\d{8}_\d{6}_\d{6}\.png$')
            with poses.csv_path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            with joint.csv_path.open(newline='') as stream:
                joint_rows = list(csv.DictReader(stream))

        self.assertEqual([r['time_s'] for r in rows], [r['time_s'] for r in joint_rows])
        self.assertEqual([r['step'] for r in rows], ['0', '1'])
        self.assertEqual({r['episode_outcome'] for r in rows}, {'incomplete'})
        self.assertEqual({r['frame_id'] for r in rows}, {'UR5/base_link'})
        np.testing.assert_allclose([float(rows[0][f'mouth_{axis}_m']) for axis in 'xyz'], node.live_mouth)
        camera_rotation = Rotation.from_quat([getattr(mouth.pose.orientation, axis) for axis in 'xyzw'])
        exported_mouth = Rotation.from_quat([float(rows[0][f'mouth_q{axis}']) for axis in 'xyzw'])
        outward = camera_rotation.apply([0., 0., 1.])
        np.testing.assert_allclose(exported_mouth.apply([0., 0., -1.]), outward, atol=1e-7)
        np.testing.assert_allclose([float(rows[0][f'mouth_open_dir_{axis}']) for axis in 'xyz'], outward, atol=1e-7)
        self.assertTrue(all(np.isnan(float(rows[1][f'mouth_{axis}_m'])) for axis in 'xyz'))
        np.testing.assert_allclose([float(rows[1][f'spoon_{axis}_m']) for axis in 'xyz'], expected_spoon)
        np.testing.assert_allclose([float(rows[1][f'spoon_q{axis}']) for axis in 'wxyz'], expected_spoon_quat, atol=1e-7)

    def test_timing_continues_through_feed_and_reset_on_the_joint_time_axis(self):
        def run(node):
            def tick():
                node.tick()
                if node.joint_angle_recorder is not None:
                    node.joint_angle_recorder.record(node.JOINT_NAMES, node.current_joint_pos)

            del node.compute_wrist_wrench_observation
            node.wrench_filter_step = 0
            node.wrist_wrench_filtered = np.zeros(6, dtype=np.float32)
            node.wrist_wrench_raw = np.zeros(6, dtype=np.float32)
            node.visual_follow_config.insert_depth = -0.008
            tick()
            for _ in range(60):
                node.send_sample()
                tick()
                if node.fsm_state == 'VISUAL_FEED':
                    break
            self.assertEqual(node.fsm_state, 'VISUAL_FEED')
            # The locked feed and withdrawal proceed with no new camera frames.
            for _ in range(120):
                tick()
                if node.reset_started:
                    break
            self.assertTrue(node.reset_started)
            node.wrist_wrench_raw[0] = 1.0
            for _ in range(5):
                tick()
            node.current_joint_pos = node.DEFAULT_JOINT_POS.copy()
            for _ in range(60):
                tick()
                if node.reset_finished:
                    break
            self.assertEqual(node.fsm_state, 'DONE')

        baseline = self.direct_node()
        run(baseline)
        node = self.direct_node()
        self.add_timing_policy(node)

        def clock():
            return node.now_ns

        with (TemporaryDirectory() as directory,
              patch('deploy.run_task.perf_counter_ns', clock),
              patch('python.utils.joint_angle_recorder.perf_counter_ns', clock)):
            joint = node.joint_angle_recorder = JointAngleRecorder(
                Path(directory), node.JOINT_NAMES, node.control_period, 'motion', start_ns=clock(),
            )
            timing = node.control_timing_recorder = ControlTimingRecorder(
                Path(directory), start_ns=clock(),
            )
            del node.save_joint_angle_curve
            with patch.object(joint, 'close', wraps=joint.close) as close_joint, \
                    patch.object(timing, 'save', wraps=timing.save) as save_timing:
                run(node)
                close_joint.assert_called_once_with(end_time_s=timing.last_time_s)
                save_timing.assert_called_once_with(end_time_s=timing.last_time_s)
            self.assertFalse(joint.record(node.JOINT_NAMES, node.current_joint_pos))
            self.assertTrue(joint.png_path.is_file())
            self.assertTrue(timing.png_path.is_file())
            with timing.csv_path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row['state'] for row in rows}, {
                'VISUAL_TRACK', 'VISUAL_FEED', 'SUCCESS_HOLD', 'SUCCESS_WITHDRAW', 'RESET',
            })
            self.assertEqual(rows[-1]['state'], 'RESET')
            np.testing.assert_allclose(
                [float(row['interval_ms']) for row in rows[1:]], node.control_period * 1000.,
            )
            self.assertGreater(joint.last_time_s, 0.)
            self.assertLessEqual(timing.last_time_s - joint.last_time_s, 2 * node.control_period)

        np.testing.assert_array_equal(node.commands, baseline.commands)
        self.assertEqual(node.wrench_filter_step, baseline.wrench_filter_step)
        np.testing.assert_array_equal(node.wrist_wrench_policy_obs, baseline.wrist_wrench_policy_obs)
        self.assertEqual(len(node.trajectories), 2)
        self.assertEqual(node.trajectories, baseline.trajectories)

    def test_switch_off_restores_policy_loading(self):
        node = HybridNode()
        node.VISUAL_ONLY_MODE = False
        args = SimpleNamespace(model_path='arm.pt', device='cpu', policy_backend='torchscript')
        with patch('deploy.run_task.HarlArmPolicy') as policy_class:
            node.load_control_policies(args)
            self.assertEqual(policy_class.call_count, 2)
        self.assertFalse(node.visual_only_mode)
        self.assertTrue(node.learned_safety_enabled)
        self.assertIsNotNone(node.policy)
        self.assertIsNotNone(node.safety_policy)

    def test_waiting_distance_default_depends_on_locked_visual_mode_and_allows_override(self):
        cases = ((True, True, [], 0.10), (False, True, [], 0.06),
                 (True, False, [], 0.06), (True, True, ['--follow-standoff', '0.08'], 0.08))
        for visual_only, locked, cli, standoff in cases:
            with (self.subTest(visual_only=visual_only, locked=locked, cli=cli),
                  patch.object(ArmPolicyDeployNode, 'VISUAL_ONLY_MODE', visual_only),
                  patch.object(ArmPolicyDeployNode, 'VISUAL_FEED_LOCKED_MODE', locked),
                  patch('sys.argv', ['run_task.py', *cli])):
                args, _ = parse_args()
                self.assertEqual(args.follow_standoff, standoff)

    def test_starts_tracking_without_fixed_target_or_policy_then_waits_for_vision(self):
        node = self.direct_node()
        before = node.current_joint_pos.copy()
        node.tick()
        self.assertTrue(node.visual_follow_started)
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        self.assertIsNone(node.mouth_pos)
        self.assertIsNone(node.visual_anchor)
        self.assertIsNotNone(node.episode_start_time_ns)
        for _ in range(20):
            node.tick()
        np.testing.assert_array_equal(node.current_joint_pos, before)
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        self.assertEqual(len(node.commands), 1, 'Only initial hold, no motion to the fixed point')
        node.send_sample(gap_mm=5.)
        node.tick()
        np.testing.assert_allclose(node.visual_anchor, node.live_mouth)
        self.assertIsNone(node.policy)

    def test_robot_readiness_is_required_before_startup(self):
        for missing in ('feedback', 'controller', 'tf'):
            with self.subTest(missing=missing):
                node = self.direct_node()
                if missing == 'feedback':
                    node.data_is_stale.return_value = True
                elif missing == 'controller':
                    node.ros_control_is_ready.return_value = False
                else:
                    node.lookup_ee_pose = Mock(return_value=None)
                node.tick()
                self.assertFalse(node.visual_follow_started)
                self.assertEqual(node.commands, [])
                self.assertIsNone(node.episode_start_time_ns)

    def test_follows_from_more_than_25_cm_away_then_enforces_target_travel_limit(self):
        node = self.direct_node()
        spoon, _ = node.spoon_pose()
        node.live_mouth = spoon + node.mouth_axis * 0.30
        node.tick()
        node.send_sample(gap_mm=5.)
        node.tick()
        np.testing.assert_allclose(node.visual_anchor, node.live_mouth)
        node.visual_raw_pos = node.visual_anchor + [0., 0., node.visual_follow_config.max_travel + 0.001]
        node.tick()
        self.assertTrue(node.visual_holding)
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        node.visual_raw_pos = node.live_mouth.copy()
        for _ in range(540):
            node.send_sample(gap_mm=5.)
            node.tick()
        actual, _ = node.spoon_pose()
        waiting = node.live_mouth - node.mouth_axis * 0.06
        self.assertLess(np.linalg.norm(actual - waiting), np.linalg.norm(spoon - waiting) - 0.10)
        self.assertGreater(len(node.commands), 50, 'Distance from startup must not block visual commands')
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')

    def test_complete_direct_feed_and_withdrawal_uses_no_actors(self):
        node = self.direct_node()
        node.visual_follow_config.insert_depth = -0.008
        node.tick()
        for _ in range(60):
            node.send_sample()
            node.tick()
            if node.fsm_state == 'VISUAL_FEED':
                break
        self.assertEqual(node.fsm_state, 'VISUAL_FEED')
        self.assertEqual(node.visual_feed_insert_depth, -0.008)
        for _ in range(600):
            # Reuse the locked trajectory when the camera is occluded.
            node.tick()
            if node.reset_started:
                break
        self.assertTrue(node.reset_started, node.logger.mock_calls[-10:])
        self.assertEqual(node.episode_stop_reason, 'SUCCESS')
        self.assertIsNone(node.policy)
        self.assertIsNone(node.safety_policy)
        self.assertEqual(len(node.trajectories), 2)
        self.assertGreater(len(node.safety_gain_curve_rows), 0)
        self.assertTrue(all(row['grec'] == 0. for row in node.safety_gain_curve_rows))

    def test_direct_dry_run_publishes_no_joint_motion(self):
        node = self.direct_node(dry_run=True)
        node.live_mouth += [0., 0., 0.02]
        node.tick()
        for _ in range(30):
            node.send_sample(gap_mm=5.)
            node.tick()
        self.assertEqual(node.fsm_state, 'VISUAL_TRACK')
        self.assertEqual(node.commands, [])
        self.assertEqual(node.trajectories, [])

    def test_direct_mode_enforces_withdrawal_limit_without_cli_follow_flag(self):
        with patch.object(ArmPolicyDeployNode, 'VISUAL_ONLY_MODE', True), \
                patch('sys.argv', ['run_task.py', '--withdraw-distance', '0.08']), patch('sys.stderr'):
            with self.assertRaises(SystemExit):
                parse_args()


if __name__ == '__main__':
    unittest.main()
