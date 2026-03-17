"""
FloraSense AI — CLI Entry Point
================================
A Click-powered command-line interface for the full FloraSense pipeline.

Commands
--------
  generate    Generate a synthetic sensor dataset.
  train       Train the plant-health classifier.
  predict     Run a one-shot prediction from sensor readings.
  connect     Test the connection to the ESP32 sensor node.
  dashboard   Launch the Streamlit monitoring dashboard.
  setup       Run generate → train in sequence (full setup).

Usage
-----
    python app.py --help
    python app.py generate
    python app.py train
    python app.py predict --moisture 45 --temperature 24 --humidity 60 --vibration 0.1
    python app.py connect --ip http://192.168.1.105/sensor
    python app.py dashboard --ip http://192.168.1.105/sensor
    python app.py setup
"""

import os
import sys
import subprocess

import click

# ─────────────────────────────────────────────────────────
# Defaults
# ─────────────────────────────────────────────────────────

DEFAULT_DATASET  = os.path.join("data",   "plant_dataset.csv")
DEFAULT_MODEL    = os.path.join("models", "plant_model.pkl")
DEFAULT_ESP32_IP = "http://192.168.x.x/sensor"
FEATURE_COLS     = ["moisture", "temperature", "humidity", "vibration"]


# ─────────────────────────────────────────────────────────
# CLI Group
# ─────────────────────────────────────────────────────────

@click.group()
@click.version_option(version="1.0.0", prog_name="FloraSense")
def cli():
    """FloraSense AI — plant health monitoring CLI."""


# ─────────────────────────────────────────────────────────
# generate
# ─────────────────────────────────────────────────────────

@cli.command()
@click.option(
    "--samples", "-s",
    default=800,
    show_default=True,
    type=click.IntRange(min=10),
    help="Number of synthetic samples to generate per class.",
)
@click.option(
    "--output", "-o",
    default=DEFAULT_DATASET,
    show_default=True,
    type=click.Path(dir_okay=False, writable=True),
    help="Path to write the generated CSV dataset.",
)
def generate(samples: int, output: str) -> None:
    """Generate a synthetic sensor dataset for training."""
    import generate_dataset as gd

    # Patch module-level constants so the function uses our values
    gd.SAMPLES_PER_CLASS = samples
    gd.OUTPUT_PATH       = output

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    gd.main()


# ─────────────────────────────────────────────────────────
# train
# ─────────────────────────────────────────────────────────

@cli.command()
@click.option(
    "--dataset", "-d",
    default=DEFAULT_DATASET,
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, readable=True),
    help="Path to the training CSV dataset.",
)
@click.option(
    "--output", "-o",
    default=DEFAULT_MODEL,
    show_default=True,
    type=click.Path(dir_okay=False, writable=True),
    help="Path to save the trained model bundle (.pkl).",
)
def train(dataset: str, output: str) -> None:
    """Train the RandomForest plant-health classifier."""
    import train_model as tm

    tm.DATASET_PATH = dataset
    tm.MODEL_PATH   = output

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    tm.main()


# ─────────────────────────────────────────────────────────
# predict
# ─────────────────────────────────────────────────────────

@cli.command()
@click.option("--moisture",    "-m", required=True, type=float, help="Soil moisture reading (0–100).")
@click.option("--temperature", "-t", required=True, type=float, help="Ambient temperature in °C.")
@click.option("--humidity",    "-h", required=True, type=float, help="Relative humidity in % (0–100).")
@click.option("--vibration",   "-v", required=True, type=float, help="Vibration / movement score.")
@click.option(
    "--model", "-M",
    default=DEFAULT_MODEL,
    show_default=True,
    type=click.Path(dir_okay=False, readable=True),
    help="Path to the trained model bundle (.pkl).",
)
def predict(moisture: float, temperature: float, humidity: float, vibration: float, model: str) -> None:
    """Run a one-shot plant-health prediction from sensor readings."""
    import joblib
    import numpy as np

    if not os.path.exists(model):
        raise click.ClickException(
            f"Model not found: '{model}'\n  → Run  python app.py train  first."
        )

    bundle  = joblib.load(model)
    clf     = bundle["model"]
    encoder = bundle["encoder"]

    X      = np.array([[moisture, temperature, humidity, vibration]])
    label  = encoder.inverse_transform(clf.predict(X))[0]
    probs  = clf.predict_proba(X)[0]

    click.echo("")
    click.echo("  Sensor input")
    click.echo("  ─────────────────────────────────")
    click.echo(f"  Moisture    : {moisture}")
    click.echo(f"  Temperature : {temperature} °C")
    click.echo(f"  Humidity    : {humidity} %")
    click.echo(f"  Vibration   : {vibration}")
    click.echo("")
    click.echo(f"  Predicted state : {click.style(label, bold=True, fg='green')}")
    click.echo("")
    click.echo("  Class probabilities")
    click.echo("  ─────────────────────────────────")
    for cls, prob in sorted(zip(encoder.classes_, probs), key=lambda x: -x[1]):
        bar    = "█" * int(prob * 30)
        marker = " ◀" if cls == label else ""
        click.echo(f"  {cls:<14}  {prob:.3f}  {bar}{marker}")
    click.echo("")


# ─────────────────────────────────────────────────────────
# connect
# ─────────────────────────────────────────────────────────

@cli.command()
@click.option(
    "--ip", "-i",
    default=DEFAULT_ESP32_IP,
    show_default=True,
    help="ESP32 sensor endpoint URL.",
)
@click.option(
    "--timeout", "-T",
    default=5,
    show_default=True,
    type=click.IntRange(min=1),
    help="HTTP request timeout in seconds.",
)
@click.option(
    "--readings", "-r",
    default=1,
    show_default=True,
    type=click.IntRange(min=1, max=100),
    help="Number of sensor readings to fetch after a successful connection test.",
)
def connect(ip: str, timeout: int, readings: int) -> None:
    """Test the connection to the ESP32 sensor node and fetch readings."""
    import time
    from esp32_client import ESP32Client

    client = ESP32Client(ip=ip, timeout=timeout)

    click.echo(f"\n  Connecting to {ip} …")
    ok, msg = client.test_connection()

    if not ok:
        raise click.ClickException(f"Connection failed — {msg}")

    click.echo(f"  {click.style('Connected', fg='green', bold=True)}  {msg}")

    if readings > 0:
        click.echo(f"\n  Fetching {readings} reading(s) …\n")
        for i in range(readings):
            reading = client.fetch_with_retry()
            if reading is None:
                click.echo(f"  [{i + 1}/{readings}] Failed to fetch reading.")
            else:
                click.echo(
                    f"  [{i + 1}/{readings}]  "
                    f"moisture={reading.moisture:.1f}  "
                    f"temp={reading.temperature:.1f}°C  "
                    f"humidity={reading.humidity:.1f}%  "
                    f"vibration={reading.vibration:.3f}"
                )
            if i < readings - 1:
                time.sleep(1)

    click.echo("")


# ─────────────────────────────────────────────────────────
# dashboard
# ─────────────────────────────────────────────────────────

@cli.command()
@click.option(
    "--ip", "-i",
    default=None,
    help="Override the ESP32 sensor endpoint URL in the dashboard.",
)
@click.option(
    "--port", "-p",
    default=8501,
    show_default=True,
    type=click.IntRange(min=1024, max=65535),
    help="Port for the Streamlit server.",
)
@click.option(
    "--browser/--no-browser",
    default=True,
    show_default=True,
    help="Automatically open the dashboard in a browser tab.",
)
def dashboard(ip: str | None, port: int, browser: bool) -> None:
    """Launch the Streamlit plant-monitoring dashboard."""
    cmd = [
        sys.executable, "-m", "streamlit", "run", "dashboard.py",
        "--server.port", str(port),
    ]

    if not browser:
        cmd += ["--server.headless", "true"]

    env = os.environ.copy()
    if ip:
        env["FLORASENSE_ESP32_IP"] = ip
        click.echo(f"  ESP32 IP overridden → {ip}")

    click.echo(f"  Starting dashboard on http://localhost:{port} …\n")

    try:
        subprocess.run(cmd, env=env, check=True)
    except KeyboardInterrupt:
        click.echo("\n  Dashboard stopped.")
    except subprocess.CalledProcessError as exc:
        raise click.ClickException(f"Streamlit exited with code {exc.returncode}.")


# ─────────────────────────────────────────────────────────
# setup  (generate → train)
# ─────────────────────────────────────────────────────────

@cli.command()
@click.option("--samples", "-s", default=800, show_default=True, type=click.IntRange(min=10),
              help="Samples per class for dataset generation.")
@click.option("--dataset", "-d", default=DEFAULT_DATASET, show_default=True,
              type=click.Path(dir_okay=False, writable=True),
              help="Path to write the generated CSV and train from.")
@click.option("--model", "-M", default=DEFAULT_MODEL, show_default=True,
              type=click.Path(dir_okay=False, writable=True),
              help="Path to save the trained model bundle.")
@click.pass_context
def setup(ctx: click.Context, samples: int, dataset: str, model: str) -> None:
    """Full setup: generate dataset then train the model."""
    click.echo(click.style("\n  Step 1 / 2 — Generating dataset\n", bold=True))
    ctx.invoke(generate, samples=samples, output=dataset)

    click.echo(click.style("\n  Step 2 / 2 — Training model\n", bold=True))
    ctx.invoke(train, dataset=dataset, output=model)

    click.echo(click.style("\n  Setup complete. Run  python app.py dashboard  to start monitoring.\n", fg="green", bold=True))


# ─────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli()
