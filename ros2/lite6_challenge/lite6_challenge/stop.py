"""Operator stop (FR-08), ready before the motion starts: every ENTER publishes the stop at once.

    ros2 run lite6_challenge challenge_stop

`ros2 topic pub --once` does the same but takes about 1 s to start. A stop sent while no command is
running is lost (it is not kept for the next one).
"""

import time

import rclpy
from std_msgs.msg import Empty


def main():
    rclpy.init()
    node = rclpy.create_node('challenge_stop')
    pub = node.create_publisher(Empty, '/challenge/stop', 10)
    print('STOP ready: ENTER stops the arm (Ctrl+C leaves)', flush=True)
    try:
        while True:
            input()
            n = pub.get_subscription_count()
            pub.publish(Empty())
            print(f'{time.strftime("%H:%M:%S")} ' + ('STOP sent' if n else 'no command running: nothing to stop'),
                  flush=True)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
