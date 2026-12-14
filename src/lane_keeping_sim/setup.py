import os
from glob import glob

from setuptools import setup

package_name = 'lane_keeping_sim'


def tree(src):
    """Install every file under `src`, preserving the directory layout."""
    out = []
    for root, _, files in os.walk(src):
        if files:
            out.append((os.path.join('share', package_name, root), [os.path.join(root, f) for f in files]))
    return out


setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/worlds', glob('worlds/*')),
        ('share/' + package_name + '/rviz', glob('rviz/*')),
    ] + tree('models'),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mohammed Bajhaw',
    maintainer_email='MohammedBajhaw@users.noreply.github.com',
    description='Vision-based lane keeping simulation in Gazebo',
    license='MIT',
    entry_points={
        'console_scripts': [
            'lane_detector = lane_keeping_sim.lane_detector:main',
            'lane_controller = lane_keeping_sim.controller:main',
            'lane_evaluator = lane_keeping_sim.evaluator:main',
            'lane_hud = lane_keeping_sim.hud:main',
        ],
    },
)
