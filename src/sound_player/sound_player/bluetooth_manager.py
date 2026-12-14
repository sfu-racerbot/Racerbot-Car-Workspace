
import subprocess
from pathlib import Path


class BluetoothManager:

    def __init__(self, script_path, logger):
        self.script_path = Path(script_path)
        self.logger = logger

    def connect(self):
        if not self.script_path.is_file():
            self.logger.error(
                f'Bluetooth script not found: {self.script_path}'
            )
            return False

        try:
            self.logger.info('Connecting to Bluetooth speaker...')

            result = subprocess.run(
                ['bash', str(self.script_path)],
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.stdout:
                self.logger.info(result.stdout.strip())

            if result.returncode != 0:
                self.logger.error(
                    f'Bluetooth connection failed: {result.stderr}'
                )
                return False

            self.logger.info('Bluetooth connection script completed.')
            return True

        except subprocess.TimeoutExpired:
            self.logger.error('Bluetooth connection timed out.')
            return False

        except Exception as exc:
            self.logger.error(
                f'Bluetooth connection error: {exc}'
            )
            return False
