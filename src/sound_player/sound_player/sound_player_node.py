
import queue
import subprocess
import threading
from pathlib import Path

import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory

from std_msgs.msg import String
from std_srvs.srv import Trigger

from sound_player.bluetooth_manager import BluetoothManager


class SoundPlayerNode(Node):

    def __init__(self):
        super().__init__('sound_player_node')

        package_dir = Path(get_package_share_directory('sound_player'))
        self.declare_parameter(
            'sounds_dir', str(package_dir / 'sounds')
        )
        self.declare_parameter('volume', 0.8)
        self.declare_parameter('queue_size', 10)
        self.declare_parameter('bluetooth_script', '')
        self.declare_parameter(
            'sound_map',
            [
                'startup=startup.wav',
                'shutdown=shutdown.wav',
            ]
        )

        #Connect Bluetooth
        script_path = self.get_parameter(
            'bluetooth_script'
        ).value
        self.bluetooth_manager = BluetoothManager(
            script_path,
            self.get_logger()
        )
        self.bluetooth_connected = self.bluetooth_manager.connect()

        self.sounds_dir = Path(
            self.get_parameter('sounds_dir').value
        ).expanduser().resolve()

        self.volume = float(self.get_parameter('volume').value)

        if not 0.0 <= self.volume <= 1.0:
            raise ValueError('Volume must be between 0.0 and 1.0')

        self.sound_map = {}

        for entry in self.get_parameter('sound_map').value:
            if '=' not in entry:
                self.get_logger().warning(
                    f'Ignoring invalid sound mapping: {entry}'
                )
                continue

            key, filename = entry.split('=', 1)
            self.sound_map[key.strip()] = filename.strip()

        self.play_queue = queue.Queue(
            maxsize=int(self.get_parameter('queue_size').value)
        )

        self.process_lock = threading.Lock()
        self.current_process = None
        self.shutdown_event = threading.Event()

        self.play_sub = self.create_subscription(
            String,
            '/sound_player/play',
            self.play_callback,
            10
        )

        self.stop_service = self.create_service(
            Trigger,
            '/sound_player/stop',
            self.stop_callback
        )

        self.worker = threading.Thread(
            target=self.playback_worker,
            daemon=True
        )
        self.worker.start()

        self.get_logger().info('Sound player node started')

    def play_callback(self, msg):
        sound_id = msg.data.strip()

        if sound_id not in self.sound_map:
            self.get_logger().warning(
                f'Unknown sound ID: {sound_id}'
            )
            return

        filename = self.sound_map[sound_id]
        filepath = (self.sounds_dir / filename).resolve()

        # Prevent paths from escaping the configured sounds directory.
        if not filepath.is_relative_to(self.sounds_dir):
            self.get_logger().error('Invalid sound file path')
            return

        if not filepath.is_file():
            self.get_logger().error(
                f'Sound file not found: {filepath}'
            )
            return

        try:
            self.play_queue.put_nowait((sound_id, filepath))
            self.get_logger().info(f'Queued sound: {sound_id}')
        except queue.Full:
            self.get_logger().warning('Playback queue is full')

    def playback_worker(self):
        while not self.shutdown_event.is_set():

            try:
                item = self.play_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is None:
                self.play_queue.task_done()
                break

            sound_id, filepath = item

            try:
                command = [
                    'gst-launch-1.0',
                    '-q',
                    'playbin',
                    f'uri={filepath.as_uri()}',
                    f'volume={self.volume}'
                ]
                self.get_logger().info(
                    f'Playing: {sound_id}'
                )

                process = subprocess.Popen(command)

                with self.process_lock:
                    self.current_process = process

                return_code = process.wait()

                if return_code != 0:
                    self.get_logger().error(
                        f'Playback failed: {sound_id}'
                    )

            except Exception as exc:
                self.get_logger().error(
                    f'Audio playback error: {exc}'
                )

            finally:
                with self.process_lock:
                    self.current_process = None

                self.play_queue.task_done()

    def stop_callback(self, request, response):
        # Clear pending sounds.
        while True:
            try:
                self.play_queue.get_nowait()
                self.play_queue.task_done()
            except queue.Empty:
                break
        # Stop current playback.
        with self.process_lock:
            process = self.current_process
        if process and process.poll() is None:
            process.terminate()
        response.success = True
        response.message = 'Playback stopped and queue cleared'

        return response

    def destroy_node(self):
        self.shutdown_event.set()
        with self.process_lock:
            process = self.current_process
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
        self.play_queue.put(None)
        self.worker.join(timeout=3)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SoundPlayerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
