from setuptools import find_packages, setup

package_name = 'lite6_challenge'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/challenge.yaml', 'config/ufactory_services.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='grupo5',
    maintainer_email='grupo5@example.com',
    description='Challenge: tic-tac-toe with the UFACTORY Lite 6 (Robotics 02000537).',
    license='MIT',
    entry_points={
        'console_scripts': [
            'challenge = lite6_challenge.node:main',
            'challenge_survey = lite6_challenge.survey:main',
            'challenge_analyse = lite6_challenge.analyse:main',
            'challenge_stop = lite6_challenge.stop:main',
        ],
    },
)
