from setuptools import find_packages, setup

package_name = 'turtlebot_estimation'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Stefan',
    maintainer_email='stefan@example.com', # Kannst du optional anpassen
    description='Zustandsschätzung für den TurtleBot4 (KF, EKF, PF)',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'kalman_filter_node = turtlebot_estimation.kalman_filter_node:main'
        ],
    },
)
