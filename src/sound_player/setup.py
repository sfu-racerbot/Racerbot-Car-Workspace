import os
from glob import glob
from setuptools import setup

package_name = 'sound_player'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/sound_player_launch.py',
        ]),
        ('share/' + package_name + '/config', [
            'config/sound_player.yaml',
        ]),
        ('share/' + package_name + '/sounds', [
            'sounds/shutdown.wav',
            'sounds/startup.wav',
        ]),
        ('share/' + package_name + '/scripts', [
            'scripts/connect_bluetooth.py',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SFU Racerbot',
    maintainer_email='bryanmaubc@gmail.com',
    description='ROS 2 sound effects and audio playback node',
    license='MIT',
    entry_points={
        'console_scripts': [
            'sound_player_node = sound_player.sound_player_node:main',
        ],
    },
)
