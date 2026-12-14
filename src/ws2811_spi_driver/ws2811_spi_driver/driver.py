"""SPI waveform encoder and transport for WS2811 LEDs.

Encoding assumes an SPI bit cell of 3 bits:
  WS2811 0 -> 100 (one SPI clock high)
  WS2811 1 -> 110 (two SPI clocks high)
At 2.4 MHz, each encoded WS2811 bit is 1.25 us.
Validate timing against the exact LED/strip revision in use.
"""
import time

try:
    import spidev
except ImportError:
    spidev = None


class WS2811SPI:
    def __init__(self, brightness=1.0, color_order="GRB", reset_us=80):
        if spidev is None:
            raise RuntimeError("python3-spidev is missing. Install it with apt.")
        self.spi = spidev.SpiDev()
        # connects to the linux device: /dev/spidev0.0
        # Pin 19 (SPI0_MOSI) : Din, Pin 25 (GND), 
        # Leave unconnected: Pin 23 (SCK), Pin 21 (MISO), Pin 24 (CS0) 
        self.spi.open(int(0), int(0))
        self.spi.max_speed_hz = int(2_400_000)
        self.spi.mode = 0
        #self.spi.bits_per_word = 8
        self.brightness = max(0.0, min(1.0, float(brightness)))
        self.color_order = color_order.upper()
        if sorted(self.color_order) != ["B", "G", "R"]:
            raise ValueError("color_order must be RGB, RBG, GRB, GBR, BRG, or BGR")
        self.reset_us = max(50, int(reset_us))

    @staticmethod
    def _encode_byte(value):
        out = bytearray()
        for bit in range(7, -1, -1): # 7, 6, ... 1, 0
            # 0 => 100; 1 => 110. Pack three-bit symbols MSB first.
            symbol = 0b110 if (value >> bit) & 1 else 0b100
            # 8 symbols = 24 bits = 3 bytes; accumulate in integer.
            out.append(symbol)
        packed = 0
        for symbol in out:
            packed = (packed << 3) | symbol
        return packed.to_bytes(3, "big")

    def _encode_rgb(self, rgb):
        r, g, b = [max(0, min(255, int(round(c * self.brightness)))) for c in rgb]
        channels = {"R": r, "G": g, "B": b}
        payload = bytearray()
        for channel in self.color_order:
            payload.extend(self._encode_byte(channels[channel]))
        return payload

    def show(self, pixels):
        """Send an iterable of (R,G,B) integer triples."""
        payload = bytearray()
        for rgb in pixels:
            if len(rgb) != 3:
                raise ValueError("Each pixel must contain exactly 3 values (R,G,B)")
            payload.extend(self._encode_rgb(rgb))
        if payload:
            self.spi.xfer2(list(payload))
        # WS2811 latch/reset: hold data low. SPI clocks zero bits.
        time.sleep(self.reset_us / 1_000_000.0)

    def set_brightness(self, value):
        self.brightness = max(0.0, min(1.0, float(value)))

    def close(self):
        if self.spi:
            self.spi.close()
