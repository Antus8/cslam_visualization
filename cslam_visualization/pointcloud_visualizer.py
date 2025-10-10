import rclpy
from rclpy.node import Node
from rclpy.time import Duration
import numpy as np

from cslam_common_interfaces.msg import VizPointCloud
from visualization_msgs.msg import MarkerArray, Marker
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
import math
from cslam_visualization.utils.transform import Transform
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import PointCloud2
from distinctipy import distinctipy
import copy
from tf2_ros import TransformBroadcaster
from cslam.utils.point_cloud2 import read_points, read_points_numpy_filtered
from struct import pack, unpack
import open3d

class PointCloudVisualizer():

    def __init__(self, node, params, pose_graph_viz):
        self.node = node
        self.params = params
        self.pose_graph_viz = pose_graph_viz
        self.markers_publisher = self.node.create_publisher(
            Marker, "/cslam/viz/cloudmarker", 10)
        self.visualizer_update_period_ms_ = self.params["visualization_update_period_ms"]  
        self.pointclouds_subscriber = self.node.create_subscription(
            VizPointCloud, '/cslam/viz/keyframe_pointcloud', self.pointclouds_callback, 10)
        self.pointclouds = {}
        self.timer = self.node.create_timer(
            self.visualizer_update_period_ms_ / 1000.0,
            self.visualization_callback)

        self.previous_poses = {}
        self.tfs_to_publish = []
        self.markers_to_publish = []
        self.pointclouds_to_publish = []
        self.pointclouds_keys_published = set()
        self.tf_broadcaster = TransformBroadcaster(self.node)

        self.rotation_to_sensor_frame = Transform(quat=[1, 0, 0, 0], pos=[0, 0, 0])
        if self.params["rotation_to_sensor_frame"] is not None:
            self.rotation_to_sensor_frame = Transform(quat=self.params["rotation_to_sensor_frame"], pos=self.rotation_to_sensor_frame.position())
            self.node.get_logger().info("rotation_to_sensor_frame: {} ".format(self.params["rotation_to_sensor_frame"]))


    def pointclouds_callback(self, msg):
        if msg.robot_id not in self.pointclouds:
            self.pointclouds[msg.robot_id] = []
        self.pointclouds[msg.robot_id].append(msg)

    def pose_to_transform(self, pose):
        quat = [pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z]
        pos = [pose.position.x, pose.position.y, pose.position.z]
        return Transform(quat=quat, pos=pos)

    def point_to_array(self, point):
        pos = np.array([point.x, point.y, point.z, 1.0])
        return pos

    def rgb_value_to_color(self, rgb):
        b = pack('f', rgb)
        val = unpack('i', b)[0]
        color = ColorRGBA()
        color.r = float((val >> 16) & 0x0000ff) / 255
        color.g = float((val >> 8)  & 0x0000ff) / 255
        color.b = float((val)       & 0x0000ff) / 255
        color.a = 1.0
        return color

    def get_robot_color(self, robot_id):
        rgb = self.pose_graph_viz.colors[robot_id % self.pose_graph_viz.nb_colors]
        color = ColorRGBA()
        color.r = rgb[0] * 0.6
        color.g = rgb[1] * 0.6
        color.b = rgb[2] * 0.6
        color.a = 1.0
        return color

    def pointcloud_to_marker(self, robot_id, keyframe_id, pointcloud, ts):
        """Converts a pointcloud to a marker"""
        marker = Marker()
        marker.header.frame_id = pointcloud.header.frame_id
        marker.header.stamp = ts
        marker.type = Marker.SPHERE_LIST #Marker.POINTS
        marker.action = Marker.ADD
        marker.scale.x = self.params["voxel_size"]
        marker.scale.y = self.params["voxel_size"]
        marker.scale.z = self.params["voxel_size"]

        for point in read_points(pointcloud, skip_nans=True):
            pt = Point()
            pt.x = float(point[0])
            pt.y = float(point[1])
            pt.z = float(point[2])
            marker.points.append(pt)
            if len(point) == 4:
                marker.colors.append(self.rgb_value_to_color(point[3]))
            else:
                marker.colors.append(self.get_robot_color(robot_id))
        marker.frame_locked = True
        marker.ns = "keypoints_robot" + str(robot_id)
        marker.id = keyframe_id

        return marker                      

    def pointcloud_to_mesh_marker(self, robot_id, keyframe_id, pointcloud):
        """Converts a pointcloud to a marker"""
        marker = Marker()
        marker.header.frame_id = pointcloud.header.frame_id
        marker.header.stamp = pointcloud.header.stamp
        marker.type = Marker.TRIANGLE_LIST #Marker.POINTS
        marker.action = Marker.ADD
        marker.scale.x = 1.0
        marker.scale.y = 1.0
        marker.scale.z = 1.0

        points = []
        colors = []
        for point in read_points(pointcloud, skip_nans=True):
            pt = Point()
            pt.x = float(point[0])
            pt.y = float(point[1])
            pt.z = float(point[2])
            points.append(pt)
            if len(point) == 4:
                colors.append(self.rgb_value_to_color(point[3]))
            else:
                colors.append(self.get_robot_color(robot_id))

        pcd = open3d.geometry.PointCloud()
        np_points = read_points_numpy_filtered(pointcloud, skip_nans=True)
        pcd.points = open3d.utility.Vector3dVector(np_points)
        # Create Triangle Mesh
        pcd.estimate_normals()
        pcd.orient_normals_towards_camera_location()
        ball_radius = self.params["voxel_size"]
        mesh = open3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, open3d.utility.DoubleVector([ball_radius, ball_radius*2, ball_radius*4]))
        
        # mesh = mesh.compute_vertex_normals()
        mesh = mesh.filter_smooth_taubin(number_of_iterations=10)
        # mesh = mesh.simplify_vertex_clustering(self.params["voxel_size"])

        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()

        for triangle in mesh.triangles:
            for i in range(3):
                pt = Point()
                vertex = mesh.vertices[triangle[i]]
                pt.x = float(vertex[0])
                pt.y = float(vertex[1])
                pt.z = float(vertex[2])
                marker.points.append(pt)
                marker.colors.append(colors[triangle[i]])
        
        marker.frame_locked = False
        marker.ns = "keypoints_robot" + str(robot_id)
        marker.id = keyframe_id
        return marker



    def check_exists_or_new(self, robot_id, keyframe_id):
        if robot_id not in self.previous_poses:
            return True
        if keyframe_id not in self.previous_poses[robot_id]:
            return True
        if ("keypoints_robot" + str(robot_id), keyframe_id) not in self.pointclouds_keys_published:
            return True
        new = self.pose_graph_viz.robot_pose_graphs[robot_id][keyframe_id].pose.position
        previous = self.previous_poses[robot_id][keyframe_id].pose.position
        dist = np.linalg.norm([new.x-previous.x, new.y-previous.y, new.z-previous.z])
        if dist > 1e-2:
            return True
        return False

    def check_moved_over_threshold(self, robot_id, keyframe_id):
        new = self.pose_graph_viz.robot_pose_graphs[robot_id][keyframe_id].pose.position
        previous = self.previous_poses[robot_id][keyframe_id].pose.position
        dist = np.linalg.norm([new.x-previous.x, new.y-previous.y, new.z-previous.z])
        if dist > 1e-2:
            return True
        
        return False




    def keyframe_pointcloud_to_pose_pointcloud(self):
        """Offsets the pointclouds to the robot poses
        self.pointlocuds contain 
            - uint32 robot_id
            - uint32 keyframe_id
            - sensor_msgs/PointCloud2 pointcloud
        """
        updated_pose_graphs = self.pose_graph_viz.robot_pose_graphs
        now = rclpy.time.Time().to_msg()
        # Nodes (poses)
        for robot_id, sensor_data in self.pointclouds.items():
            if robot_id in updated_pose_graphs:
                for pcl in sensor_data:
                    if self.check_exists_or_new(robot_id, pcl.keyframe_id) and pcl.keyframe_id in updated_pose_graphs[robot_id]:
                        tf_to_publish = self.get_transform_from_relative_pose(now, updated_pose_graphs[robot_id][pcl.keyframe_id].pose, robot_id, pcl.keyframe_id)
                        self.tfs_to_publish.append(tf_to_publish)
                        
                        pcl.pointcloud.header.stamp = tf_to_publish.header.stamp
                        pcl.pointcloud.header.frame_id = tf_to_publish.child_frame_id

                        marker = Marker()
                        marker = self.pointcloud_to_marker(robot_id, pcl.keyframe_id, pcl.pointcloud, now)
                        self.markers_to_publish.append(marker)

                        self.pointclouds[robot_id].remove(pcl)

        self.check_update_previous_keyframes(updated_pose_graphs, now)
        self.previous_poses = copy.deepcopy(updated_pose_graphs)



    def check_update_previous_keyframes(self, updated_pose_graphs, ts):
        # Loop over previously added pointclouds. If there is a significant drift publish new transform to update markers poition in the map

        for ns, kf_id in self.pointclouds_keys_published:
            robot_id = int(ns.split("keypoints_robot")[1])
            
            if self.check_moved_over_threshold(robot_id, kf_id) and kf_id in updated_pose_graphs[robot_id]:
                tf_to_publish = self.get_transform_from_relative_pose(ts, updated_pose_graphs[robot_id][kf_id].pose, robot_id, kf_id)
                self.tfs_to_publish.append(tf_to_publish)
                

    def get_transform_from_relative_pose(self, ts, pose, robot_id, keyframe_id):
        tf_to_publish = TransformStamped()
        tf_to_publish.header.frame_id = str(self.pose_graph_viz.robot_ids_to_names[self.pose_graph_viz.origin_robot_ids[robot_id]]) + "_map"
        tf_to_publish.header.stamp = ts
        tf_to_publish.child_frame_id = str(self.pose_graph_viz.robot_ids_to_names[robot_id]) + "_keyframe" + str(keyframe_id)
        t = self.pose_to_transform(pose)
        t = t * self.rotation_to_sensor_frame
        tf_to_publish.transform = t.to_msg()

        return tf_to_publish
    

    def visualization_callback(self):
        self.keyframe_pointcloud_to_pose_pointcloud()
        for tf in self.tfs_to_publish:
            self.tf_broadcaster.sendTransform(tf)

        # self.node.get_clock().sleep_for(Duration(seconds=1, nanoseconds=0)) # TODO: try to remove this too

        for pc in self.markers_to_publish:
            self.pointclouds_keys_published.add((pc.ns, pc.id))
            self.markers_publisher.publish(pc)
        self.markers_to_publish = []
        self.tfs_to_publish = []