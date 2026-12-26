from setuptools import find_packages, setup

package_name = 'car_explorer'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/explore_launch.py', 'launch/autotest_launch.py',
                                                  'launch/tune_launch.py']),
        ('share/' + package_name + '/config', ['config/car_explorer.yaml', 'config/car_autotest.yaml',
                                                  'config/venue_tuner.yaml', 'config/venue_tuner_rb1.yaml',
                                                  'config/venue_tuner_rb2.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SFU Racerbot',
    maintainer_email='bryanmaubc@gmail.com',
    description=("The explorer steps gap_follow's live settings up to find the car's limits (no drive topic). "
                 "The autotester drives staged calibration manoeuvres and the venue tuner finds a floor's grip limit, "
                 "both on /drive, LB deadman required."),
    license='MIT',
    tests_require=['pytest'],
    entry_points={'console_scripts': ['explorer_node = car_explorer.explorer_node:main',
                                    'autotest_node = car_explorer.autotest_node:main',
                                    'venue_tuner_node = car_explorer.venue_tuner_node:main']},
)
