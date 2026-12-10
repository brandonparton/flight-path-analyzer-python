# Development log

## Foundation baseline

- Confirmed GitHub repository ID 1089266602, public visibility, default branch `main`, and 15 commits through `d7ca43d`. Created the development branch from that commit.
- Inspected all tracked code, README, license, sample and tests. The strict viewer requires nine numeric fields, accepts irregular sampling and preserves extra columns. The included example adds yaw.
- Installed the existing editable package into a local Python 3.14 environment. All 130 baseline tests passed in 2.34 s.
- Executed the original application on the sample. The notebook JSON renderer required IPython, so the headless baseline used a Plotly external renderer that writes each real figure to standalone HTML. Both 3D path and telemetry view completed.
- Keep the original package and entry point. Build the analytics API alongside it and keep raw files read-only. See [roadmap](ROADMAP.md).
