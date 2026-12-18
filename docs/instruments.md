# Instruments

## Rationale

TURBAN's processing pipelines (e.g. `ShearProcessing`) are deliberately instrument-agnostic: they start from Level 1 data, i.e. time series already converted to physical units, following the ATOMIX processing levels. Everything that is specific to a particular instrument — its raw file format, channel layout, calibration coefficients, and the way sensor speed is obtained — is handled *before* Level 1, in `turban.instruments`, but could as well be handled by whatever scripts the user might have lying around on their computer. The main point is that it produces a `Level1` object (e.g. `ShearLevel1`) that can then be plugged into `turban/process/`. 

This separation means that

- the dissipation-rate estimation is identical for every instrument, so results
  from different platforms are directly comparable and benchmarked against the
  same ATOMIX reference data;
- supporting a new instrument only requires a reader that produces a Level 1
  object (e.g. [`ShearLevel1`][turban.process.shear.api.ShearLevel1]); no
  processing code needs to change, and it does not have to be committed to this repository or even be maintained as part of TURBAN - though it would pay off to pin the TURBAN version for a given set of scripts
- instrument-specific choices (calibrations, sensor speed, CTD channel mapping)
  are made explicitly in one place and stored with the data.

Each instrument therefore comes with

1. an **instrument configuration**, a child class of
   `turban.instruments.generic.config.InstrumentConfig` (a pydantic model, so it can be
   serialised to and from JSON or whatever data format you like), holding calibration and setup information, and
2. a **reader/converter** that turns raw files into a Level 1 object, typically an
   implementation of `turban.instruments.generic.api.Instrument.file_to_shear_level1`.

The resulting Level 1 object is then passed to the processing pipeline as described in
the [User Manual](manual.md). If your instrument is not (yet) supported, you can
still use TURBAN by constructing the Level 1 object directly from your own arrays,
or by loading an ATOMIX-compliant netCDF file (though at your own risk since they are not 100% standardized).

## Instruments supported as part of TURBAN so far

- [**MSS**](mss.md) — the MSS microstructure profiler by Sea & Sun Technology.
  Reads `.MRD` files written by the SST-SDA software; includes shear and
  microtemperature channels.
- [**MicroRider**](microrider.md) — the Rockland Scientific MicroRider. Reads `.p`
  files; sensor speed is provided through swappable sensor speed plugins to
  accommodate different deployment platforms.
