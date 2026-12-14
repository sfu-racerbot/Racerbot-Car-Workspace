import subprocess
import time

# Replace with your Bluetooth speaker's MAC address
SPEAKER_MAC = "XX:XX:XX:XX:XX:XX"

def run_command(cmd):
    """Executes a shell command and returns its output."""
    result = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    return result.stdout.strip(), result.stderr.strip()

def is_connected(mac):
    """Checks if the Bluetooth device is currently connected."""
    out, _ = run_command(f"bluetoothctl info {mac}")
    return "Connected: yes" in out

def connect_speaker(mac, retries=5, delay=3):
    """Attempts to power on Bluetooth and connect to the speaker."""
    run_command("bluetoothctl power on")
    
    for attempt in range(1, retries + 1):
        if is_connected(mac):
            print(f"Speaker ({mac}) is already connected.")
            return True
            
        print(f"Attempt {attempt}/{retries}: Connecting to {mac}...")
        out, err = run_command(f"bluetoothctl connect {mac}")
        
        if "Connection successful" in out or is_connected(mac):
            print("Successfully connected!")
            return True
            
        time.sleep(delay)
        
    print("Failed to connect after multiple attempts.")
    return False

def set_default_audio_sink(mac):
    """Routes system audio to the connected Bluetooth speaker via PulseAudio."""
    # PulseAudio formats MAC addresses with underscores instead of colons
    formatted_mac = mac.replace(":", "_")
    out, _ = run_command("pactl list short sinks")
    
    for line in out.splitlines():
        if formatted_mac in line:
            sink_name = line.split()[1]
            run_command(f"pactl set-default-sink {sink_name}")
            print(f"Default audio output set to: {sink_name}")
            return True
            
    print("Could not find Bluetooth audio sink in PulseAudio.")
    return False

if __name__ == "__main__":
    if connect_speaker(SPEAKER_MAC):
        # Give PulseAudio a moment to register the new audio sink
        time.sleep(2)
        set_default_audio_sink(SPEAKER_MAC)
