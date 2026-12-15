from glob import glob
from setuptools import setup

package_name = 'pde3802_pose'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Group 01',
    maintainer_email='IE165@live.mdx.ac.uk',
    description='PDE3802 Assessment 2: object pose estimation to TF',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'object_pose_node = pde3802_pose.object_pose_node:main',
        ],
    },
)
