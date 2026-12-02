import sys

import cv2
import mediapipe as mp
import numpy as np
import pyrealsense2 as rs
import math
from std_msgs.msg import Float32

# --- ROS2 和 转换库 ---
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor # 引入多线程执行器
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from scipy.spatial.transform import Rotation as R

class FacePosePublisher(Node):
    UPPER_LIP_SUPPORT = (37, 0, 267)
    LOWER_LIP_SUPPORT = (84, 17, 314)
    INNER_LIP_SECTIONS = ((80, 88), (81, 178), (82, 87), (13, 14), (312, 317), (311, 402), (310, 318))

    def __init__(self, node_name, camera_frame_id, publish_topic, serial_number):
        # 节点名称必须在初始化时传递
        super().__init__(node_name)
        
        # --- 0. 参数配置 (直接通过构造函数传递，不再使用declare_parameter) ---
        self.camera_frame_id = camera_frame_id
        self.publish_topic = publish_topic
        self.serial_number = serial_number
        
        # 使用配置的话题创建发布器
        self.publisher_ = self.create_publisher(PoseStamped, self.publish_topic, 10)
        # 【新增】嘴巴距离发布器
        # 话题名: /{node_name}/mouth_dist
        self.mouth_dist_publisher_ = self.create_publisher(Float32, f'/{node_name}/mouth_dist', 10)
        self.mouth_opening_publisher_ = self.create_publisher(Vector3Stamped, f'/{node_name}/mouth_opening', 10)
        self.head_publisher = None
        if camera_frame_id == 'wrist_cam_optical_frame':
            self.head_publisher = self.create_publisher(PoseStamped, f'/{node_name}/head_pose', 10)
            self.verified_opening_publisher = self.create_publisher(
                Vector3Stamped, f'/{node_name}/verified_mouth_opening', 10
            )
        # 【新增】用于存储最新的图像给主线程显示
        self.latest_image = None
        
        # --- 1. 初始化模块 ---
        self.init_realsense()
        self.init_mediapipe()

        # --- 2. 定义3D人脸模型 (仅用于solvePnP姿态估计) ---
        self.model_points_3d = np.array([
            (0.0, 0.0, 0.0),             # 鼻尖 (Nose tip) - 1
            (0.0, 85, -60),         # 下巴 (Chin) - 152
            (65, -45, -50),        # 右眼右角 (Left eye left corner) - 33
            (-65, -45, -50),         # 左眼左角 (Right eye right corner) - 263
            (25, 40, -40),       # 右嘴角 (Left Mouth corner) - 61
            (-25, 40, -40)         # 左嘴角 (Right mouth corner) - 291
        ], dtype=np.float64)
        self.model_points_indices = [1, 152, 33, 263, 61, 291]
        
        # 目标点使用嘴部中心
        self.mouth_indices = [13, 14, 78, 308] 
        # 【新增】用于计算嘴唇垂直距离的地标点索引
        self.TOP_LIP_IDX = 13
        self.BOTTOM_LIP_IDX = 14
        
        self.get_logger().info(f"人脸位姿发布节点 '{node_name}' 已启动. 序列号: {serial_number}, 帧: {self.camera_frame_id}, 话题: {self.publish_topic}...")

        # 创建一个定时器来代替 run_loop 中的无限循环
        self.timer = self.create_timer(1/30.0, self.timer_callback) # 约30FPS

    def init_realsense(self):
        self.pipeline = rs.pipeline()
        config = rs.config()
        
        # 仅当提供了序列号时才启用设备
        if self.serial_number:
            config.enable_device(self.serial_number)
            
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        try:
            profile = self.pipeline.start(config)
        except RuntimeError as e:
            self.get_logger().error(f"节点 '{self.get_name()}' 无法启动 Realsense Pipeline (序列号: {self.serial_number}): {e}")
            raise e
            
        align_to = rs.stream.color
        self.align = rs.align(align_to)
        
        # 获取内参，注意：如果启用不同的设备，需要确保获取的是当前设备的内参
        self.intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.camera_matrix = np.array([[self.intr.fx, 0, self.intr.ppx],
                                       [0, self.intr.fy, self.intr.ppy],
                                       [0, 0, 1]], dtype=np.float32)
        self.dist_coeffs = np.zeros(4)
        #获得深度比例
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        self.get_logger().info(f"检测到深度单位比例: {self.depth_scale}")
        # 打印内参进行调试：如果 D405 的 fx 在 400-600 之间是正常的
        self.get_logger().info(f"D405 内参: fx={self.intr.fx}, fy={self.intr.fy}, ppx={self.intr.ppx}, ppy={self.intr.ppy}")

    def init_mediapipe(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.8,
                                  min_tracking_confidence=0.8)
        self.mp_drawing = mp.solutions.drawing_utils
        
    def depth_patch_point(self, depth_image, uv):
        u, v = map(round, uv)
        height, width = depth_image.shape
        if not (2 <= u < width - 2 and 2 <= v < height - 2):
            return None
        patch = depth_image[v - 2:v + 3, u - 2:u + 3]
        valid = patch[patch > 0]
        if valid.size < 13:
            return None
        low, depth, high = np.percentile(valid, [25, 50, 75]) * self.depth_scale
        if high - low > 0.02:
            return None
        return np.asarray(rs.rs2_deproject_pixel_to_point(self.intr, [float(u), float(v)], float(depth)))

    def upper_face_pose(self, depth_image, landmarks, pixel_coordinates):
        """Measure a rigid head reference from the outer eye corners and nose tip."""
        points = []
        for index in (33, 263, 1):
            point = self.depth_patch_point(depth_image, pixel_coordinates(landmarks[index]))
            if point is None:
                return None
            points.append(point)
        points = np.asarray(points)
        left, right, nose = points
        center = (left + right) * 0.5
        x = right - left
        eye_distance = np.linalg.norm(x)
        if not 0.055 <= eye_distance <= 0.135:
            return None
        x /= eye_distance
        y = nose - center
        y -= (y @ x) * x
        nose_distance = np.linalg.norm(y)
        if not 0.018 <= nose_distance <= 0.080:
            return None
        y /= nose_distance
        rotation = R.from_matrix(np.column_stack((x, y, np.cross(x, y))))
        return center, rotation, points[:, 2]

    @staticmethod
    def lip_point_matches_upper_face(point, head):
        center, rotation, depths = head
        x, y, z = rotation.inv().apply(point - center)
        return (abs(x) <= 0.045 and 0.012 <= y <= 0.125 and abs(z) <= 0.05
                and float(np.min(depths)) - 0.025 <= point[2] <= float(np.max(depths)) + 0.04)

    def lip_surface_depth(self, depth_image, pixels, indices, head):
        depths = []
        for index in indices:
            point = self.depth_patch_point(depth_image, pixels(index))
            if point is not None and self.lip_point_matches_upper_face(point, head):
                depths.append(point[2])
        if len(depths) < 2:
            return None
        depths.sort()
        pairs = list(zip(depths, depths[1:]))
        near, far = min(pairs, key=lambda pair: pair[1] - pair[0])
        return (near + far) * 0.5 if far - near <= 0.025 else None

    def verified_lip_separation(self, depth_image, pixels, head):
        """Validate both lips on face surfaces and measure the gap at a common depth."""
        if head is None:
            return None, '缺少同帧上脸深度'
        top_depth = self.lip_surface_depth(depth_image, pixels, self.UPPER_LIP_SUPPORT, head)
        bottom_depth = self.lip_surface_depth(depth_image, pixels, self.LOWER_LIP_SUPPORT, head)
        if top_depth is None or bottom_depth is None:
            return None, '上唇或下唇缺少一致的人脸深度'
        if abs(top_depth - bottom_depth) > 0.035:
            return None, '上下唇支撑面的深度相差过大'
        top = np.asarray(pixels(self.TOP_LIP_IDX), dtype=float)
        bottom = np.asarray(pixels(self.BOTTOM_LIP_IDX), dtype=float)
        outer = np.asarray(pixels(17), dtype=float) - pixels(0)
        height, width = depth_image.shape
        if not (np.all(top >= 0) and np.all(bottom >= 0)
                and np.all(top < [width, height]) and np.all(bottom < [width, height])):
            return None, '内唇关键点超出图像'
        outer_norm = np.linalg.norm(outer)
        if outer_norm < 1.:
            return None, '外唇关键点重合'
        direction = outer / outer_norm
        gap_pixels = float(np.clip((bottom - top) @ direction, 0., outer_norm))
        center = (top + bottom) * 0.5
        depth = (top_depth + bottom_depth) * 0.5
        center_point = np.asarray(rs.rs2_deproject_pixel_to_point(self.intr, center.tolist(), depth))
        if not self.lip_point_matches_upper_face(center_point, head):
            return None, '内唇位置与上脸不一致'
        return self.lip_gap_at_depth(center, direction, gap_pixels, depth), ''

    def lip_gap_at_depth(self, center, direction, gap_pixels, depth):
        start = np.asarray(rs.rs2_deproject_pixel_to_point(
            self.intr, (center - direction * gap_pixels * 0.5).tolist(), depth
        ))
        end = np.asarray(rs.rs2_deproject_pixel_to_point(
            self.intr, (center + direction * gap_pixels * 0.5).tolist(), depth
        ))
        return end - start

    def visible_rgb_lip_separation(self, image_rgb, depth_image, pixels, head):
        """Measure visible opening sections when aligned depth is missing on the lips."""
        outer = np.asarray(pixels(17), dtype=float) - pixels(0)
        outer_height = np.linalg.norm(outer)
        if not math.isfinite(outer_height) or outer_height < 1.:
            return None
        direction = outer / outer_height
        _, _, face_depths = head
        # The nearer upper-face surface gives a conservative pixel-to-meter scale.
        depth = float(np.min(face_depths))
        foreground_limit = (depth - 0.025) / self.depth_scale
        face_far_limit = (float(np.max(face_depths)) + 0.04) / self.depth_scale
        height, width = depth_image.shape
        visible = []
        offsets = np.array([-0.70, -0.22, 0., 0.22, 0.70])

        for upper, lower in self.INNER_LIP_SECTIONS:
            top = np.asarray(pixels(upper), dtype=float)
            bottom = np.asarray(pixels(lower), dtype=float)
            gap_pixels = float((bottom - top) @ direction)
            if not 5. <= gap_pixels <= outer_height:
                continue
            center = (top + bottom) * 0.5
            center_point = np.asarray(rs.rs2_deproject_pixel_to_point(self.intr, center.tolist(), depth))
            if not self.lip_point_matches_upper_face(center_point, head):
                continue
            # Sample across the actual inner lip landmarks. The two outer
            # samples are on the lips, with three more within the aperture.
            coords = np.rint(center + offsets[:, None] * (bottom - top)).astype(int)
            if np.any(coords < 1) or np.any(coords >= [width - 1, height - 1]):
                continue
            depths = np.array([depth_image[v - 1:v + 2, u - 1:u + 2] for u, v in coords])
            edges = depths[[0, -1]]
            face_returns = edges[(edges >= foreground_limit) & (edges <= face_far_limit)]
            if face_returns.size < 3:
                continue
            local_foreground_limit = max(foreground_limit, float(np.median(face_returns)) - 0.018 / self.depth_scale)
            foreground = (depths > 0) & (depths < local_foreground_limit)
            if np.any(np.count_nonzero(foreground, axis=(1, 2)) >= 3):
                continue
            colors = np.array([image_rgb[v - 1:v + 2, u - 1:u + 2] for u, v in coords])
            luminance = np.median(colors @ [0.299, 0.587, 0.114], axis=(1, 2))
            edge_light = min(luminance[0], luminance[-1])
            if np.count_nonzero(luminance[1:-1] <= edge_light - max(10., edge_light * 0.15)) < 2:
                continue
            visible.append((gap_pixels, center))

        # Require independent visible sections. Use the smaller gap of the
        # confirming sections so one exaggerated landmark pair cannot open the gate.
        visible.sort(key=lambda section: section[0], reverse=True)
        for i, (gap_pixels, center) in enumerate(visible):
            if any(np.linalg.norm(center - other) >= 4. for _, other in visible[:i]):
                return self.lip_gap_at_depth(center, direction, gap_pixels, depth)
        return None

    def opening_message(self, separation, acquisition_stamp):
        opening = Vector3Stamped()
        opening.header.stamp = acquisition_stamp
        opening.header.frame_id = self.camera_frame_id
        opening.vector.x, opening.vector.y, opening.vector.z = map(float, separation)
        return opening

    def publish_camera_pose(self, publisher, position, rotation, acquisition_stamp):
        msg = PoseStamped()
        msg.header.stamp = acquisition_stamp
        msg.header.frame_id = self.camera_frame_id
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, position)
        q = msg.pose.orientation
        q.x, q.y, q.z, q.w = map(float, rotation.as_quat())
        publisher.publish(msg)

    def timer_callback(self):
        """代替 run_loop 中的一次循环迭代"""
        
        # 1. 获取帧
        try:
            # 使用 try_wait_for_frames 避免阻塞 timer
            frames = self.pipeline.wait_for_frames(timeout_ms=1000) 
            if not frames:
                return
        except Exception as e:
            self.get_logger().error(f"等待帧时出错: {e}")
            return
            
        # 2. 帧处理与对齐
        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            return
        # Pose and lip opening share one acquisition stamp; do not refresh it in fusion.
        acquisition_stamp = self.get_clock().now().to_msg()
        # --- [关键修改 A] 保存原始数据 (未旋转前) 用于位姿计算 ---
        # raw_color_image = np.asanyarray(color_frame.get_data()) 
        # raw_depth_image = np.asanyarray(depth_frame.get_data()) 
        

        # 3. 新增：腕部相机旋转逻辑
        color_image = np.asanyarray(color_frame.get_data()) # 将原始数据转为 numpy 数组
        depth_image = np.asanyarray(depth_frame.get_data()) # 获取深度图的 numpy 数组，以便后续同步旋转
        img_h, img_w = color_image.shape[:2]
        # 仅针对腕部相机进行 180 度旋转
        # is_wrist_cam = (self.camera_frame_id == 'wrist_cam_optical_frame')
        # if is_wrist_cam:
        #     color_image = cv2.rotate(color_image, cv2.ROTATE_180)
        #     depth_image = cv2.rotate(depth_image, cv2.ROTATE_180)
        # -----------------------
        self.latest_image = color_image # 只需要将画好线和框的图片存起来，供主线程显示
        # 4. MediaPipe 处理（使用旋转后的图像）
        image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)
        
        # --- 位姿计算与发布 ---
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # 可视化 (在另一个线程中运行时，尽量避免CV操作，但这里保留)
                self.mp_drawing.draw_landmarks(
                    image=color_image, landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1))

                # --- [关键修改 B] 坐标映射函数 ---
                # 将旋转图上的坐标点映射回原始图上的坐标点
                # def get_orig_uv(landmark):
                #     u_rot = landmark.x * img_w
                #     v_rot = landmark.y * img_h
                #     if is_wrist_cam:
                #         # 180度映射逻辑: 原始 = 宽/高 - 旋转后
                #         return (float(img_w - u_rot), float(img_h - v_rot))
                #     return (float(u_rot), float(v_rot))
                def get_orig_uv(landmark):
                    u = landmark.x * img_w
                    v = landmark.y * img_h
                    return (float(u), float(v))
                
                # # --- 步骤 1: 使用 solvePnP 获取姿态 (Rotation) ---
                # image_points_2d = np.array([
                #     (int(face_landmarks.landmark[idx].x * img_w), int(face_landmarks.landmark[idx].y * img_h))
                #     for idx in self.model_points_indices
                # ], dtype=np.float64)
                # --- 步骤 1: 使用映射回来的【原始 2D 点】进行 solvePnP ---
                image_points_2d_orig = np.array([
                    get_orig_uv(face_landmarks.landmark[idx])
                    for idx in self.model_points_indices
                ], dtype=np.float64)

                success, rotation_vector, _ = cv2.solvePnP(
                    self.model_points_3d, image_points_2d_orig, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
                )

                head = None
                if self.head_publisher is not None:
                    head = self.upper_face_pose(depth_image, face_landmarks.landmark, get_orig_uv)
                    if head is not None:
                        self.publish_camera_pose(self.head_publisher, head[0], head[1], acquisition_stamp)

                mouth_pixels = [get_orig_uv(face_landmarks.landmark[i]) for i in self.mouth_indices]
                u, v = np.clip(np.mean(np.asarray(mouth_pixels).astype(int), axis=0).astype(int),
                               [0, 0], [img_w - 1, img_h - 1])
                depth = float(depth_image[v, u] * self.depth_scale)
                have_mouth_pose = success and depth > 0
                raw_gap_mm = None
                if have_mouth_pose:
                    lips = []
                    for index in (self.TOP_LIP_IDX, self.BOTTOM_LIP_IDX):
                        lu, lv = np.clip(np.asarray(get_orig_uv(face_landmarks.landmark[index])).astype(int),
                                         [0, 0], [img_w - 1, img_h - 1])
                        lip_depth = float(depth_image[lv, lu] * self.depth_scale)
                        if lip_depth <= 0:
                            break
                        lips.append(np.asarray(rs.rs2_deproject_pixel_to_point(
                            self.intr, [float(lu), float(lv)], lip_depth
                        )))
                    if len(lips) == 2:
                        top, bottom = lips
                        separation = bottom - top
                        raw_gap_mm = float(np.linalg.norm(separation) * 1000.)
                        self.mouth_dist_publisher_.publish(Float32(data=raw_gap_mm))
                        self.mouth_opening_publisher_.publish(self.opening_message(separation, acquisition_stamp))
                        self.get_logger().info(
                            f'[{self.get_name()}] Mouth Dist (3D): {raw_gap_mm:.2f} mm',
                            throttle_duration_sec=0.5,
                        )
                if self.head_publisher is not None:
                    def pixels(index):
                        return get_orig_uv(face_landmarks.landmark[index])

                    verified, reason = self.verified_lip_separation(depth_image, pixels, head)
                    source = '唇部深度'
                    if verified is None and head is not None:
                        verified = self.visible_rgb_lip_separation(image_rgb, depth_image, pixels, head)
                        source = '彩色图可见开口'
                        if verified is None:
                            reason += '，彩色图未确认可见开口'
                    if verified is not None:
                        self.verified_opening_publisher.publish(self.opening_message(verified, acquisition_stamp))
                        reason = f'validated={np.linalg.norm(verified) * 1000.:.1f}mm, source={source}'
                    raw = '无' if raw_gap_mm is None else f'{raw_gap_mm:.1f}mm'
                    self.get_logger().info(f'腕部开口校验: raw={raw}, {reason}', throttle_duration_sec=1.0)
                if have_mouth_pose:
                    position = rs.rs2_deproject_pixel_to_point(self.intr, [float(u), float(v)], depth)
                    rotation = R.from_rotvec(rotation_vector.ravel())
                    self.publish_camera_pose(self.publisher_, position, rotation, acquisition_stamp)
                    x, y, z = position
                    self.get_logger().info(
                        f'[{self.get_name()}] Pos: ({x:.2f}, {y:.2f}, {z:.2f})',
                        throttle_duration_sec=0.5,
                    )


    def visualize_all_info(self, image, rvec, tvec, mouth_center_2d, mouth_3d_coords_cm):
        """在图像上绘制所有需要的信息"""
        # (可视化代码保持不变，省略以节省空间)
        axis_points_3d = np.array([(0,0,0), (5,0,0), (0,5,0), (0,0,5)], dtype=np.float64)
        axis_points_2d, _ = cv2.projectPoints(axis_points_3d, rvec, tvec, self.camera_matrix, self.dist_coeffs)
        axis_points_2d = axis_points_2d.astype(int).reshape(-1, 2)
        cv2.line(image, axis_points_2d[0], axis_points_2d[1], (255,0,0), 3)   
        cv2.line(image, axis_points_2d[0], axis_points_2d[2], (0,255,0), 3)
        cv2.line(image, axis_points_2d[0], axis_points_2d[3], (0,0,255), 3)

        cv2.circle(image, tuple(mouth_center_2d), 5, (0, 0, 255), -1)

        mouth_text = f"Mouth Pos (cm): {np.array2string(mouth_3d_coords_cm, precision=1)}" \
                     if mouth_3d_coords_cm is not None else "Mouth Pos (cm): N/A"
        cv2.putText(image, mouth_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        rmat, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        cv2.putText(image, f"Pitch: {angles[0]:.1f}, Yaw: {angles[1]:.1f}, Roll: {angles[2]:.1f}", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        base_y = 90
        cv2.putText(image, "R Matrix:", (10, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        for i in range(3):
            row_str = f"[{rmat[i, 0]:.2f}, {rmat[i, 1]:.2f}, {rmat[i, 2]:.2f}]"
            cv2.putText(image, row_str, (10, base_y + 25 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


    def cleanup(self):
        self.timer.cancel()
        self.pipeline.stop()
        self.face_mesh.close()
        # cv2.destroyAllWindows() # 在主程序结束后统一清理
        self.get_logger().info(f"节点 '{self.get_name()}' 资源已清理。")

def main(args=None):
    args = list(sys.argv if args is None else args)
    with_fixed = '--with-fixed-camera' in args
    rclpy.init(args=[arg for arg in args if arg != '--with-fixed-camera'])
    wrist_serial = '335122270893'
    fixed_serial = '043322071261'
    wrist_node = FacePosePublisher(
        node_name='wrist_face_pose_node',
        camera_frame_id='wrist_cam_optical_frame',
        publish_topic='/wrist_face_pose',
        serial_number=wrist_serial,
    )
    cameras = [(wrist_node, 'Wrist Camera (MediaPipe)')]
    if with_fixed:
        fixed_node = FacePosePublisher(
            node_name='fixed_face_pose_node',
            camera_frame_id='fixed_cam_optical_frame',
            publish_topic='/fixed_face_pose',
            serial_number=fixed_serial,
        )
        cameras.append((fixed_node, 'Fixed Camera (MediaPipe)'))

    executor = MultiThreadedExecutor()
    for node, _ in cameras:
        executor.add_node(node)
    try:
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.01)
            for node, window in cameras:
                if node.latest_image is not None:
                    cv2.imshow(window, node.latest_image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        wrist_node.get_logger().error(f'执行器发生异常: {exc}')
    finally:
        executor.shutdown()
        for node, _ in cameras:
            node.cleanup()
            node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
