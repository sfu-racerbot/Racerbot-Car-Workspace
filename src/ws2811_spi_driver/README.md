# ws2811_spi_driver

ROS 2 Python driver for WS2811 addressable RGB strips using SPI on Jetson Orin Nano.

## Important hardware notes

- Use a dedicated regulated 12 V supply sized for the strip. 
- Connect Jetson ground and LED-supply ground together.
- Confirm the correct SPI header pins, SPI controller/device node, and pinmux for your exact Orin Nano carrier board / JetPack release. This package uses `/dev/spidev0.0` (bus 0, device 0)
- Connect SPI MOSI to LED DIN. Do not connect MISO or SCLK to the strip.
- The strip's arrow/data direction must point toward the LEDs from DIN.

## Install dependencies

On Ubuntu/JetPack, with ROS 2 already installed and sourced:

```bash
sudo apt update
sudo apt install python3-spidev
```

Enable the desired SPI controller in the Jetson configuration/device tree for your carrier board. Check available devices:

```bash
ls -l /dev/spidev*
```

If no device appears, SPI is not enabled/configured yet. Do not guess the bus number from this package's default.

## Put package into Racerbot workspace

Extract/copy this folder into:

```text
~/racerbot_ws/src/ws2811_spi_driver
```

Then:

```bash
cd ~/racerbot_ws
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --symlink-install --packages-select ws2811_spi_driver
source install/setup.bash
```

If your ROS environment uses a different setup path, source the ROS 2 installation you actually installed.

## Run

Defaults: 30 LEDs, GRB order, full brightness.

```bash
ros2 run ws2811_spi_driver ws2811_node
```

Override parameters for your board:

```bash
ros2 run ws2811_spi_driver ws2811_node --ros-args \
  -p led_count:=30 \
  -p brightness:=0.25 \
  -p color_order:=GRB
```

The SPI device normally requires permissions. For a quick diagnostic only, run with `sudo` while preserving the ROS environment; for normal use, configure the appropriate udev/group permissions for your Jetson image rather than running the ROS graph as root.

## Timing and validation

The encoder maps each WS2811 data bit to three SPI bits: `0 -> 100`, `1 -> 110`. At 2.4 MHz this gives a 1.25 us symbol. WS2811-compatible parts and clones can have different timing tolerances; verify the waveform with a logic analyzer or oscilloscope and test with a short strip at low brightness first. The driver waits 80 us after transmission for the latch/reset interval. If your strip behaves incorrectly, check (in order): common ground, level shifter, DIN direction, color order, SPI device/pinmux, and signal timing.

## Limitations

- This is a best-effort Linux SPI implementation, not a hard-real-time driver. SPI controller gaps and kernel scheduling can affect the waveform on some Jetson configurations.
- The node currently supports full-strip color and RGB pixel-array commands. It does not implement animation scheduling or a custom message package.
