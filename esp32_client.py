"""
FloraSense AI — ESP32 Sensor Client
=====================================
Provides a clean interface for fetching real-time sensor data from
an ESP32 (30-pin) microcontroller over Wi-Fi via HTTP.

Expected ESP32 endpoint response (JSON):
    {
      "moisture":    55,
      "temperature": 23.5,
      "humidity":    62,
      "vibration":   0.12
    }

Configuration
-------------
Set ESP32_IP to the IP printed on the Serial Monitor when the ESP32
boots on your Wi-Fi network.  Example:
    ESP32_IP = "http://192.168.1.105/sensor"

Usage
-----
    from esp32_client import ESP32Client

    client = ESP32Client(ip="http://192.168.1.105/sensor")

    ok, msg = client.test_connection()
    if ok:
        data = client.fetch()
        print(data)   # {'moisture': 55, 'temperature': 23.5, ...}
"""

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

import requests  # still used by dashboard/app imports

# ─────────────────────────────────────────────────────────
# USER CONFIGURATION
# Change this to your ESP32's IP address + endpoint.
# ─────────────────────────────────────────────────────────
ESP32_IP: str = "http://192.168.x.x/sensor"   # ← PASTE YOUR ESP32 IP HERE


# ─────────────────────────────────────────────────────────
# Expected JSON keys from ESP32
# ─────────────────────────────────────────────────────────
REQUIRED_KEYS: list[str] = ["moisture", "temperature", "humidity", "vibration"]

# HTTP request timeout in seconds
REQUEST_TIMEOUT: int = 5


# ─────────────────────────────────────────────────────────
# Sensor Data Container
# ─────────────────────────────────────────────────────────
@dataclass
class SensorReading:
    """Holds one complete reading from all four sensors."""
    moisture:    float    # 0 – 100 %
    temperature: float    # °C
    humidity:    float    # 0 – 100 %
    vibration:   float    # 0.0 – 1.0  (normalised)

    def to_list(self) -> list:
        """Return values as a flat list matching FEATURE_COLS order."""
        return [self.moisture, self.temperature, self.humidity, self.vibration]

    def to_dict(self) -> dict:
        return {
            "moisture":    self.moisture,
            "temperature": self.temperature,
            "humidity":    self.humidity,
            "vibration":   self.vibration,
        }

    def __str__(self) -> str:
        return (
            f"Moisture={self.moisture:.1f}%  "
            f"Temp={self.temperature:.1f}°C  "
            f"Humidity={self.humidity:.1f}%  "
            f"Vibration={self.vibration:.3f}"
        )


# ─────────────────────────────────────────────────────────
# ESP32 Client
# ─────────────────────────────────────────────────────────
class ESP32Client:
    """
    HTTP client for the FloraSense ESP32 sensor node.

    Parameters
    ----------
    ip      : Full URL to the sensor endpoint, e.g.
              "http://192.168.1.105/sensor"
    timeout : Per-request timeout in seconds (default 5)
    """

    def __init__(self, ip: str = ESP32_IP, timeout: int = REQUEST_TIMEOUT):
        self.ip      = self._normalize_url(ip)
        self.timeout = timeout
        self._last_reading: Optional[SensorReading] = None

    @staticmethod
    def _normalize_url(ip: str) -> str:
        """
        Accept any of these user inputs and return a full URL:
          10.162.106.99            → http://10.162.106.99/sensor
          10.162.106.99/sensor     → http://10.162.106.99/sensor
          http://10.162.106.99     → http://10.162.106.99/sensor
          http://10.162.106.99/sensor → http://10.162.106.99/sensor
        """
        url = ip.strip().rstrip("/")
        # Add scheme if missing
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        # Add /sensor path if no path given
        from urllib.parse import urlparse
        parsed = urlparse(url)
        if parsed.path in ("", "/"):
            url = url + "/sensor"
        return url

    def _http_get_json(self, url: str) -> dict:
        """
        Fetch JSON via a raw HTTP/1.0 socket request.

        HTTP/1.0 has no keep-alive by default, so the ESP32's WebServer
        closes the TCP connection after each response.  We read until
        the socket returns empty bytes (clean close) OR until the OS
        raises ConnectionResetError / WinError 10054 (forced close) —
        both mean we have the full response body.
        """
        from urllib.parse import urlparse as _up
        p    = _up(url)
        host = p.hostname
        port = p.port or 80
        path = p.path or "/"

        request = (
            f"GET {path} HTTP/1.0\r\n"
            f"Host: {host}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode()

        sock = socket.create_connection((host, port), timeout=self.timeout)
        try:
            sock.sendall(request)
            chunks: list[bytes] = []
            try:
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
            except ConnectionResetError:
                pass   # ESP32 sent RST after body — data already received
        finally:
            sock.close()

        raw_response = b"".join(chunks).decode("utf-8", errors="replace")
        # Split HTTP status + headers from body
        if "\r\n\r\n" in raw_response:
            _, _, body = raw_response.partition("\r\n\r\n")
        else:
            body = raw_response

        return json.loads(body.strip())

    # ─────────────────────────────────────────────────────
    # Connection Test
    # ─────────────────────────────────────────────────────

    def test_connection(self) -> tuple[bool, str]:
        """
        Attempt a single HTTP GET to the ESP32 endpoint.

        Returns
        -------
        (True,  "Connected")      on success
        (False, error_message)    on any failure
        """
        try:
            data = self._http_get_json(self.ip)
            missing = [k for k in REQUIRED_KEYS if k not in data]
            if missing:
                return False, (
                    f"ESP32 responded but JSON is missing keys: {missing}\n"
                    f"  Received: {list(data.keys())}"
                )

            return True, "Connected"

        except ConnectionRefusedError:
            return False, (
                f"Cannot reach ESP32 at '{self.ip}'.\n"
                "  → Check that both devices are on the same Wi-Fi network\n"
                "    and the IP address is correct."
            )
        except (socket.timeout, TimeoutError):
            return False, (
                f"ESP32 did not respond within {self.timeout}s.\n"
                "  → The device may be powered off or overloaded."
            )
        except urllib.error.HTTPError as e:
            return False, f"HTTP error from ESP32: {e.code} {e.reason}"
        except urllib.error.URLError as e:
            return False, f"Cannot reach ESP32: {e.reason}"
        except (json.JSONDecodeError, ValueError):
            return False, (
                "ESP32 returned non-JSON data.\n"
                "  → Double-check the Arduino sketch endpoint format."
            )
        except OSError as e:
            return False, f"Network error: {e}"
        except Exception as e:
            return False, f"Unexpected error: {e}"

    # ─────────────────────────────────────────────────────
    # Fetch One Reading
    # ─────────────────────────────────────────────────────

    def fetch(self) -> Optional[SensorReading]:
        """
        Fetch and return one SensorReading from the ESP32.

        Returns None if the request fails (caller should handle
        gracefully, e.g. display a warning in the dashboard).
        """
        try:
            raw = self._http_get_json(self.ip)

            reading = SensorReading(
                moisture    = float(raw["moisture"]),
                temperature = float(raw["temperature"]),
                humidity    = float(raw["humidity"]),
                vibration   = float(raw["vibration"]),
            )
            self._last_reading = reading
            return reading

        except (KeyError, ValueError) as e:
            print(f"[ESP32Client] Malformed response — {e}")
        except (urllib.error.URLError, OSError) as e:
            print(f"[ESP32Client] Request failed — {e}")
        except Exception as e:
            print(f"[ESP32Client] Unexpected error — {e}")

        return None

    # ─────────────────────────────────────────────────────
    # Fetch with Retry
    # ─────────────────────────────────────────────────────

    def fetch_with_retry(
        self,
        retries: int = 3,
        delay: float = 1.0,
    ) -> Optional[SensorReading]:
        """
        Attempt fetch() up to `retries` times, sleeping `delay`
        seconds between attempts.  Returns None if all fail.
        """
        for attempt in range(1, retries + 1):
            reading = self.fetch()
            if reading is not None:
                return reading
            if attempt < retries:
                print(f"[ESP32Client] Retry {attempt}/{retries} in {delay}s …")
                time.sleep(delay)
        print(f"[ESP32Client] All {retries} attempts failed.")
        return None

    # ─────────────────────────────────────────────────────
    # Last cached reading (never None after first success)
    # ─────────────────────────────────────────────────────

    @property
    def last_reading(self) -> Optional[SensorReading]:
        """Returns the most recently successful reading, or None."""
        return self._last_reading

    def __repr__(self) -> str:
        return f"ESP32Client(ip='{self.ip}', timeout={self.timeout}s)"


# ─────────────────────────────────────────────────────────
# Quick manual test
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    url = sys.argv[1] if len(sys.argv) > 1 else ESP32_IP
    print(f"FloraSense AI — ESP32 Client Test")
    print(f"Target : {url}\n")

    client = ESP32Client(ip=url)

    print("Testing connection …")
    ok, msg = client.test_connection()
    if not ok:
        print(f"[FAIL] {msg}")
        sys.exit(1)

    print(f"[OK]   {msg}\n")
    print("Fetching 5 readings (1 s apart):\n")

    for i in range(1, 6):
        reading = client.fetch()
        if reading:
            print(f"  [{i}] {reading}")
        else:
            print(f"  [{i}] Fetch failed.")
        time.sleep(1)
