# MOSRA Open

Public Python reference code for running **MOSRA (Multi-objective Schrödinger Ray Algorithm)** benchmark examples.

The repository provides:

- A runnable MOSRA optimizer implementation
- Benchmark support for ZDT, DTLZ, WFG, and CEC2009 UF problems
- GD, IGD, SP, and HV metrics
- Convergence history sampling and convergence curve plotting
- Pareto front plotting
- Excel result export

## Upload Checklist

```text
core.py
main.py
cec2009.py
requirements.txt
README.md
LICENSE
.gitignore
wfg2.png
```

## Requirements

- Python 3.9 to 3.11 is recommended
- pip

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The default configuration runs **WFG2**.

The program creates a result folder named like:

```text
MOSRA_YYYYMMDD/
```

It writes generated plots to `images/`, convergence curves to `curves/`,
and summary spreadsheets to `MOSRA_Results.xlsx`.

The Excel workbook includes:

- `Raw_Data` for final per-run metrics
- `GD` / `IGD` / `SP` / `HV` summary sheets with mean and standard deviation
- `Curve_Raw` for sampled per-generation metrics
- `Curve_*_Mean` sheets for convergence analysis

## Configuration

Edit `TEST_FUNCTIONS` in `main.py` to choose benchmark functions:

```python
TEST_FUNCTIONS = [
    "wfg2",
]
```

For multiple functions:

```python
TEST_FUNCTIONS = [
    "zdt1",
    "dtlz2",
    "wfg2",
    "uf1",
]
```

Edit the constants near the top of `core.py` to change experiment scale:

- `RUNS_PER_PROBLEM`
- `GENERATIONS`
- `POP_SIZE`
- `ARCHIVE_SIZE`
- `MAX_WORKERS`

The default `TEST_FUNCTIONS` currently runs `wfg2` for 10 independent runs.

## MOSRA mechanism

The released implementation follows the paper-level MOSRA workflow:

1. adaptive oscillatory scaling;
2. diversity-aware leader selection from an external Pareto archive;
3. leader-guided attraction inherited from SRA;
4. differential perturbation with iteration-dependent decay;
5. quantum-tunneling perturbation with iteration-dependent probability and scale;
6. Pareto-based environmental selection;
7. epsilon-grid archive maintenance with crowding-distance truncation.

## Example

![MOSRA on WFG2](wfg2.png)

## Notes

- `cec2009.py` contains the CEC2009 UF1-UF7 problems used by this repository.
- ZDT, DTLZ, and WFG benchmark definitions are obtained through `pymoo`.
- The default WFG2 plot uses a gray True PF and dark-red hollow MOSRA markers,
  matching the example figure above.
- For paper reproduction, keep the random seeds, population size, generations,
  archive size, and metric reference points consistent with the manuscript.

## Citation

If you use this code in academic work, please cite the corresponding MOSRA paper
when it is published.

## License

MIT License. See `LICENSE`.
