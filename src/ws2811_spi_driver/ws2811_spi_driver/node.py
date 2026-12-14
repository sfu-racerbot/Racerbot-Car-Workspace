import rclpy
import time
from rclpy.node import Node
from .driver import WS2811SPI


class WS2811Node(Node):
    def __init__(self):
        super().__init__('ws2811_spi_driver')
        self.declare_parameter('led_count', 30)
        self.declare_parameter('brightness', 1.0)
        self.declare_parameter('color_order', 'GRB')
        self.declare_parameter('reset_us', 80)

        self.led_count = int(self.get_parameter('led_count').value)
        if self.led_count <= 0:
            raise ValueError('led_count must be greater than zero')

        self.driver = WS2811SPI(
            brightness=self.get_parameter('brightness').value,
            color_order=self.get_parameter('color_order').value,
            reset_us=self.get_parameter('reset_us').value,
        )

    def destroy_node(self):
        if hasattr(self, 'driver'):
            self.driver.close()
        super().destroy_node()


def main(args=None):
    #initialize node
    rclpy.init(args=args)
    node = WS2811Node()
    # Animation settings
    delay = 0.1  # Seconds between LED movements
    position = 0

    try:
        while rclpy.ok():
            # Start with every LED white
            pixels = [(255, 255, 255)] * node.led_count
            # Make the current LED red
            pixels[position] = (255, 0, 0)
            # Send the complete LED sequence to the strip
            node.driver.show(pixels)
            # Move to the next LED
            position = (position + 1) % node.led_count
            # Wait before updating again
            time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        # Turn off all LEDs
        node.driver.show([(0, 0, 0)] * node.led_count)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
