from setuptools import find_packages, setup

package_name = '211_project'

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
    maintainer='simone_rossini',
    maintainer_email='simone_rossini@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
             'ekf_node = 211_project.EKF_model:main',
             'bump_and_go_node = 211_project.controller_new:main',
        ],
    },
)
