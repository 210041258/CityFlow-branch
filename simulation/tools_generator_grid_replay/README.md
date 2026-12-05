# Grid Traffic Replay: Theory and Practical Benefits

## Core ideas

Traffic simulation separates the **network model** from **traffic demand**. The network represents connectivity and geometry, while flow records specify where and when vehicles enter and which routes they follow. Keeping these inputs separate makes scenarios easier to inspect and vary.

The visualizer turns the JSON definitions into a map with road surfaces, lane boundaries, intersection outlines, stop-line positions, vehicles, and signal colors. This connects the configuration to an understandable visual result and supports review of routes, geometry, and signal mappings.

## Practical benefits

- Visualize vehicle movement and signal states for discussion.
- Generate static PNG frames.
- Reproduce the bundled scenario from the same road-network and flow inputs.
- A scenario inputs before running larger experiments with CityFlow.

## Run

From this directory:

```bash
python -m pip install numpy matplotlib
python visu.py --roadnet roadnet_3_4.json --flow flow_3_4.json
```

Optional `tabulate` provides formatted console tables; MP4 export requires FFmpeg:

```bash
python -m pip install tabulate
python visu.py --roadnet roadnet_3_4.json --flow flow_3_4.json \
  --duration 60 --dt 0.1 --save --output replay
```

Use `python visu.py --help` to see the available command-line options.

## References

SocialLight: Distributed Cooperation Learning towardsNetwork-Wide Traffic Signal Control
https://dl.acm.org/doi/epdf/10.5555/3545946.3598809

IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control
https://doi.org/10.1145/3219819.3220096

Multi-Agent Deep Reinforcement Learning for Large-Scale Traffic Signal Control
https://doi.org/10.1109/TITS.2019.2913345

CoLight: Learning Network-level Cooperation for Traffic Signal Control
https://doi.org/10.1145/3357384.3357902

Learning Phase Competition for Traffic Signal Control
https://proceedings.mlr.press/v97/zheng19d.html
