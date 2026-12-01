"""Access to GDAL command-line tools.

The rasterio wheels do not ship the ECW driver, so conversion and resampling use an external GDAL
installation (e.g. the one bundled with QGIS/OSGeo4W). On Windows its environment comes from an
OSGeo4W setup script (o4w_env.bat), configured in configs/preprocess.yaml or AEDES_GDAL_ENV.
"""

import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=None)
def gdal_environment(env_script: str | None) -> dict[str, str]:
    """Return the process environment after running the OSGeo4W setup script (if any)."""
    env = dict(os.environ)
    if not env_script:
        return env
    script = Path(env_script)
    if not script.is_file():
        raise FileNotFoundError(f"GDAL environment script not found: {script}")
    out = subprocess.run(
        f'call "{script}" >nul && set',
        shell=True, capture_output=True, text=True, errors="replace", check=True,
    ).stdout
    for line in out.splitlines():
        key, sep, value = line.partition("=")
        if sep and key:
            env[key] = value
    return env


def resolve_env_script(configured: str | None) -> str | None:
    """Environment variable AEDES_GDAL_ENV overrides the config value."""
    return os.environ.get("AEDES_GDAL_ENV") or configured


def run_gdal(args: list[str], env_script: str | None = None) -> str:
    """Run a GDAL utility (args[0] is the tool name) and return its stdout."""
    env = gdal_environment(resolve_env_script(env_script))
    exe = shutil.which(args[0], path=env.get("PATH") or env.get("Path"))
    if exe is None:
        raise FileNotFoundError(f"{args[0]} not found; set gdal_env_script or AEDES_GDAL_ENV")
    proc = subprocess.run(
        [exe, *args[1:]], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{args[0]} failed ({proc.returncode}):\n{proc.stderr.strip()}")
    return proc.stdout


def gdal_info(path: str | Path, env_script: str | None = None) -> dict:
    """gdalinfo -json without statistics or full metadata."""
    return json.loads(run_gdal(["gdalinfo", "-json", "-nomd", str(path)], env_script))
