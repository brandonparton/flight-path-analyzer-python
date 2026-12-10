# Synthetic flight scenarios

`flight_analyzer.simulation.generate_flight` returns a JSON-compatible envelope with `source="synthetic"`, generator version, full settings, aircraft profile, route and field elevation. The flight identifier hashes its configuration. Seeds select noise, phase lengths, fuel load, wind and event placement. Both aircraft profiles and all three routes are fictional.

The generator connects seven scheduled phases with continuous piecewise altitude and airspeed profiles. It adds short-correlated variability, integrates along-track ground speed to update position and integrates fuel flow in kg/h over actual time steps. Climb time, profile and configured cruise height constrain one another. Wind is a simplified along-track component. The same field elevation applies at departure and arrival. Airspeed omits compressibility and density corrections. The model does not represent certified aircraft dynamics.

Generate 300 seconds to six hours, subject to fuel capacity. A sample interval of 1–30 s must yield at least 80 observations. Use `cruise_height_ft`, `fuel_multiplier`, `wind_kt`, `step_s`, `route` and `profile` to vary a scenario. Fuel percentage and mass are distinct quantities. For undisturbed data the fuel mass decrease equals trapezoidal flow integration.

Events perturb recorded channels after the clean flight is generated. Bounds are inclusive sample times, so an instantaneous spike has zero elapsed duration and one affected sample. The envelope records channel, signed amplitude (when numerical), severity multiplier, bounds and sample count. An observed offset may reflect a sensor discrepancy. The event label identifies an injected operation only. The phase schedule and event labels are ground truth for **synthetic evaluation only**.

## Set the timing of a disturbance

Pass `--injections events.json` in place of a random event count. Times are inclusive, in seconds, and must coincide with actual sample times. These events are applied in file order. The signed amplitude is recorded in source-channel units. For fuel-flow bias the scale is proportional to the median synthetic flow. A sensor spike occupies one sample. A missing-telemetry event records the affected channel and leaves its signed amplitude empty.

```json
[
  {"category":"pitch_excursion","start_s":150,"end_s":165,"severity":0.5,"direction":-1},
  {"category":"missing_telemetry","start_s":500,"end_s":510}
]
```

```bash
flight-intel generate work/controlled.json --seed 17 --duration 600 --injections events.json --climb-factor 0.8 --descent-factor 1.1
```

Duration factors scale the seeded climb and descent time separately. The default settings preserve the original synthetic experiment IDs and recordings.
