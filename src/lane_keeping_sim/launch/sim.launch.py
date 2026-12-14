"""Start Gazebo with the race track, the lane keeping stack and the dashboard.

  ros2 launch lane_keeping_sim sim.launch.py
  ros2 launch lane_keeping_sim sim.launch.py max_speed:=12.0
  ros2 launch lane_keeping_sim sim.launch.py gui:=false rviz:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('lane_keeping_sim')
    params = os.path.join(share, 'config', 'params.yaml')
    world = os.path.join(share, 'worlds', 'lane_track.world')

    model_path = os.pathsep.join(p for p in (
        os.path.join(share, 'models'),
        os.path.expanduser('~/.gazebo/models'),
        os.environ.get('GAZEBO_MODEL_PATH', ''),
    ) if p)
    resource_path = os.environ.get('GAZEBO_RESOURCE_PATH') or '/usr/share/gazebo-11'

    # Terminals inside snap apps (e.g. VS Code) leak GTK/GIO paths that make Qt
    # tools load the snap's glibc and crash; strip them for the viewer.
    snap_env = ['GTK_PATH', 'GTK_EXE_PREFIX', 'GIO_MODULE_DIR', 'GTK_IM_MODULE_FILE',
                'GDK_PIXBUF_MODULE_FILE', 'GDK_PIXBUF_MODULEDIR', 'GSETTINGS_SCHEMA_DIR', 'LOCPATH']
    clean_prefix = 'env ' + ' '.join(f'-u {v}' for v in snap_env)

    gui = LaunchConfiguration('gui')
    max_speed = LaunchConfiguration('max_speed')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')),
        launch_arguments={'world': world, 'gui': gui, 'verbose': 'false'}.items())

    def stack_node(executable, name, extra=None):
        return Node(package='lane_keeping_sim', executable=executable, name=name, output='screen',
                    parameters=[params] + ([extra] if extra else []))

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='Show the Gazebo client'),
        DeclareLaunchArgument('hud', default_value='true', description='Open the dashboard window'),
        DeclareLaunchArgument('rviz', default_value='false', description='Open RViz'),
        DeclareLaunchArgument('max_speed', default_value='9.0', description='Top speed in m/s'),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', model_path),
        SetEnvironmentVariable('GAZEBO_RESOURCE_PATH', resource_path),
        gazebo,
        stack_node('lane_detector', 'lane_detector'),
        stack_node('lane_controller', 'lane_controller',
                   {'max_speed': max_speed}),
        stack_node('lane_evaluator', 'lane_evaluator'),
        stack_node('lane_hud', 'lane_hud'),
        Node(package='rqt_image_view', executable='rqt_image_view', name='hud_view',
             arguments=['/hud/image'], prefix=clean_prefix,
             condition=IfCondition(LaunchConfiguration('hud'))),
        Node(package='rviz2', executable='rviz2', name='rviz2',
             arguments=['-d', os.path.join(share, 'rviz', 'lane.rviz')],
             parameters=[{'use_sim_time': True}], prefix=clean_prefix,
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
