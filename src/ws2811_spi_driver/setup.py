from setuptools import setup
package_name = 'ws2811_spi_driver'
setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/ws2811_spi_driver_launch.py',
        ]),
        ('share/' + package_name + '/config', [
            'config/ws2811_spi_driver.yaml',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SFU Racerbot',
    maintainer_email='bryanmaubc@gmail.com',
    description='ROS 2 SPI driver for WS2811 LED strips',
    license='MIT',
    entry_points={'console_scripts': [
        'ws2811_node = ws2811_spi_driver.node:main',
    ]},
)
