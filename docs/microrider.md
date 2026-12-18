# MicroriderInstrument

`MicroriderInstrument` reads a RSI MicroRider binary `.p` file and converts it into a
[`ShearLevel1`][turban.process.shear.api.ShearLevel1] dataclass, ready for the turban
shear processing pipeline. Because sensor speed — the speed of the instrument relative
to the water — depends on how the instrument is deployed, it is provided through a
swappable **sensor speed plugin**.

## Quickstart

```python
import turban.instruments.microrider.sensorspeedplugins as plugins
from turban.instruments.microrider.api import MicroriderInstrument, MicroriderConfig
from turban.process.shear.api import ShearConfig
from turban.utils.filepaths import microrider_data_0413_fpath

# Processing configuration
cfg = ShearConfig(
    sampfreq=512.0,
    segment_length=1024,
    segment_overlap=512,
    chunk_length=2048,
    chunk_overlap=1024,
    freq_cutoff_antialias=None,  # with None this cutoff is not applied
    freq_cutoff_corrupt=None,  # with None this cutoff is not applied
    freq_highpass=None,  # use ATOMIX default
    spatial_response_wavenum=50.0,
    waveno_cutoff_spatial_corr=None,  # with None this cutoff is not applied
    spike_threshold=8.0,
    max_tries=10,
    spike_replace_before=256,
    spike_replace_after=256,
    spike_include_before=10,
    spike_include_after=20,
    cutoff_freq_lp=0.5,
)

# Instrument configuration
microrider_config = MicroriderConfig()

# Create the instrument and attach a sensor speed plugin
instrument = MicroriderInstrument(cfg=microrider_config)
instrument.set_sensor_speed_plugin(plugins.SensorSpeedConstant(constant_speed=0.6))

# Convert the .p file to ShearLevel1
level1 = instrument.file_to_shear_level1(microrider_data_0413_fpath, cfg=cfg)
```

`level1` is a `ShearLevel1` instance containing:

- `time` — fast-rate time vector (seconds since file epoch)
- `senspeed` — sensor speed in m/s, one value per time step
- `shear` — array of shape `(2, nsamples)`, one row per shear probe
- `section_number` — all ones (single continuous cast)


!!! note "Shear normalisation"
	The raw shear probe voltage is divided by the square of sensor speed
	(`sh.data / senspeed**2`) to obtain velocity shear in s⁻¹. Accurate sensor
	speed is therefore important for the quality of all downstream dissipation estimates.

---

## Sensor speed plugins

Sensor speed is deployment-dependent. A free-falling probe sinks under
gravity; a glider-mounted probe moves along the glider flight
path. The plugin system lets you provide the appropriate speed source
without changing any processing code.

All plugins implement `SensorSpeedABC` and must define `get_sensor_speed(t)`, which
accepts a time vector and returns a speed value for every time step.

### `SensorSpeedConstant`

Returns the same speed for all time steps. Useful for bench tests, simulations, or
deployments where the platform speed is well-known and stable.

```python
import turban.instruments.microrider.sensorspeedplugins as plugins
from turban.instruments.microrider.api import MicroriderInstrument, MicroriderConfig

cfg = MicroriderConfig()
instrument = MicroriderInstrument(cfg)

plugin = plugins.SensorSpeedConstant(constant_speed=0.6)  # 0.6 m/s
instrument.set_sensor_speed_plugin(plugin)
```

| Parameter | Type | Description |
|---|---|---|
| `constant_speed` | `float` | Sensor speed in m/s |

### `SensorSpeedEMC`

Derives sensor speed from the electromagnetic current meter channel (`U_EM`) recorded by
the MicroRider itself. The slow-rate `U_EM` data are linearly interpolated onto the fast
time grid. No constructor arguments are required; the MicroRider data are supplied
automatically when `file_to_shear_level1` is called.

```python
import turban.instruments.microrider.sensorspeedplugins as plugins
from turban.instruments.microrider.api import MicroriderInstrument, MicroriderConfig

cfg = MicroriderConfig()
instrument = MicroriderInstrument(cfg)

plugin = plugins.SensorSpeedEMC()
instrument.set_sensor_speed_plugin(plugin)
```

### `SensorSpeedLookupTable`

Accepts a user-supplied time and speed array. Useful when sensor speed has been computed
externally (e.g. from a navigation system or DVL) and is available as numpy arrays.

```python
import numpy as np
import turban.instruments.microrider.sensorspeedplugins as plugins
from turban.instruments.microrider.api import MicroriderInstrument, MicroriderConfig

cfg = MicroriderConfig()
instrument = MicroriderInstrument(cfg)

# time in s (same time base as the .p file) and speed in m/s
time_array = np.linspace(0.0, 100.0, 101)
speed_array = np.full_like(time_array, 0.6)

plugin = plugins.SensorSpeedLookupTable()
plugin.from_timeseries(t=time_array, U=speed_array)
instrument.set_sensor_speed_plugin(plugin)
```

| Method | Arguments | Description |
|---|---|---|
| `from_timeseries(t, U)` | `t`: time in s, `U`: speed in m/s | Populate the lookup table |

Speed is linearly interpolated onto the fast time grid when `get_sensor_speed` is called.

### `SensorSpeedDataFile`

Reads time and speed from a plain text file with two columns (time in s, speed in m/s),
one row per sample. Internally uses `SensorSpeedLookupTable`.

```{.python notest}
import turban.instruments.microrider.sensorspeedplugins as plugins
from turban.instruments.microrider.api import MicroriderInstrument, MicroriderConfig

cfg = MicroriderConfig()
instrument = MicroriderInstrument(cfg)

plugin = plugins.SensorSpeedDataFile(filename="path/to/speed.txt")
instrument.set_sensor_speed_plugin(plugin)
```

The file format expected by `numpy.loadtxt`:

```
# time_s   speed_ms
0.000       0.612
0.002       0.614
0.004       0.611
...
```

| Parameter | Type | Description |
|---|---|---|
| `filename` | `str` | Path to the two-column text file |

---

## Writing a custom plugin

Subclass `SensorSpeedABC` and implement `get_sensor_speed`:

```python
import numpy as np
from jaxtyping import Float
from turban.instruments.microrider.sensorspeedplugins import SensorSpeedABC, register_plugin


@register_plugin
class SensorSpeedMyCustom(SensorSpeedABC):

    def __init__(self, scale: float) -> None:
        super().__init__()
        self._scale = scale

    def get_sensor_speed(
        self, t: Float[np.ndarray, "time"]
    ) -> Float[np.ndarray, "time"]:
        # return speed at every time step in t
        return np.ones_like(t) * self._scale
```

Before `get_sensor_speed` is called, `file_to_shear_level1` hands the plugin the data read
from the `.p` file. They are available as `self.microstructure_raw_data`, so a plugin
can compute speed from any recorded channel (pressure, inclinometers, ...).

Decorating with `@register_plugin` makes the class available through the config-driven
factory (see below) and lists it in the registry for introspection. The decorator takes
no arguments: the plugin parameters are read from the signature of the constructor.
They must be named parameters (no `*args` or `**kwargs`) without default values, otherwise
`PluginError` is raised. Every parameter must thus be set in the configuration, so that a
configuration always fully describes how the data were processed.

A plugin defined in your own module is registered as `"module:ClassName"`. For
example, the class above saved in `my_plugins.py` is registered as
`"my_plugins:SensorSpeedMyCustom"`. Built-in plugins are registered under their bare
class name (e.g. `"SensorSpeedConstant"`). `plugin_name` returns the registered name
of a plugin class:

```{.python continuation}
from turban.instruments.microrider.sensorspeedplugins import plugin_name

plugin_name(SensorSpeedMyCustom)  # "my_plugins:SensorSpeedMyCustom"
```

---

## Channel configuration

By default `MicroriderInstrument` reads sensor parameters (e.g. shear probe sensitivity `sens`)
from the setup string embedded in the `.p` file. You can override individual parameters by
passing a list of dictionaries, each with the channel `name`, in
`MicroriderConfig.channel_cfgs`:

```python
from turban.instruments.microrider.api import MicroriderInstrument, MicroriderConfig

microrider_config = MicroriderConfig(
    channel_cfgs=[
        {"name": "sh1", "sens": 0.0700},  # V / (rad s⁻¹)
        {"name": "sh2", "sens": 0.0970},
    ],
)
instrument = MicroriderInstrument(cfg=microrider_config)
```

Only the given fields override the file-embedded values; all other parameters
continue to be read from the setup string embedded in the `.p` file. When the
file is read, each channel configuration is validated once: a missing
calibration parameter, a misspelt field or a channel that is not in the file
raises an error.

---

## Config-driven plugin selection

`MicroriderInstrument` also supports selecting a plugin through the instrument configuration
object, which is convenient when configuration is loaded from a file rather than
constructed in code. The relevant fields on the config are:

- `sensor_speed_plugin`: the registered name of the plugin. This is the bare class name
  for a built-in plugin (`"SensorSpeedConstant"`), or `"module:ClassName"` for a custom
  plugin (`"my_plugins:SensorSpeedMyCustom"`). For a custom plugin the module is imported
  automatically, which registers the plugin. The module must be importable, i.e. on
  `sys.path`.
- `sensor_speed_plugin_parameters`: a dictionary of constructor arguments. Every
  parameter of the plugin must be given. A missing one is logged by name and raises
  `MicroriderAPIError`, and parameters the plugin does not use are logged as a warning.

When these are set, `MicroriderInstrument` instantiates the plugin automatically at
construction time and no explicit call to `set_sensor_speed_plugin` is needed. An
unknown or unimportable plugin name raises `PluginError`.

```python
from turban.instruments.microrider.api import MicroriderInstrument, MicroriderConfig
from turban.process.shear.api import ShearConfig
from turban.utils.filepaths import microrider_data_0413_fpath

# Microrider configuration
microrider_config = MicroriderConfig(
    sensor_speed_plugin="SensorSpeedConstant",
    sensor_speed_plugin_parameters={"constant_speed": 0.6},
)

# Processing configuration
cfg = ShearConfig(
    sampfreq=512.0,
    segment_length=1024,
    segment_overlap=512,
    chunk_length=2048,
    chunk_overlap=1024,
    freq_cutoff_antialias=None,  # with None this cutoff is not applied
    freq_cutoff_corrupt=None,  # with None this cutoff is not applied
    freq_highpass=None,  # use ATOMIX default
    spatial_response_wavenum=50.0,
    waveno_cutoff_spatial_corr=None,  # with None this cutoff is not applied
    spike_threshold=8.0,
    max_tries=10,
    spike_replace_before=256,
    spike_replace_after=256,
    spike_include_before=10,
    spike_include_after=20,
    cutoff_freq_lp=0.5,
)

instrument = MicroriderInstrument(cfg=microrider_config)
# No further call to set_sensor_speed_plugin needed.
level1 = instrument.file_to_shear_level1(microrider_data_0413_fpath, cfg=cfg)
```

Calling `set_sensor_speed_plugin` after construction always works and overrides any
plugin set from the configuration, with a warning logged.
