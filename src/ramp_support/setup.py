from setuptools import find_packages, setup

package_name = 'ramp_support'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SFU Racerbot',
    maintainer_email='bryanmaubc@gmail.com',
    description='Ramps: their geometry, shared by the simulators, the course map and the drivers',
    license='MIT',
    tests_require=['pytest'],
    entry_points={'console_scripts': []},
)
