# Documentation

| Read this | To find out |
|---|---|
| [Main page](../README.md) | What StART does, how to run it, what it finds and misses |
| [Design](design.md) | How checks, the ledger, the seal and the agents fit together |
| [Browser workbench](workbench.md) | How to do a run in the browser |
| [Your own data](../examples/your_own_data.py) | The shortest use from Python |
| [Notebooks](../examples/notebooks) | Longer walkthroughs, two of them for Databricks |
| [Web app](../webapp/README.md) | How the workbench is built and hosted |
| [Private language-model gateway](../src/start/enterprise/README.md) | How to connect one |
| [`results/detection.json`](results/detection.json) | The numbers behind the main page. `make study` repeats them |
| [Benchmark report](START_SCIENTIFIC_CERTIFICATION_REPORT.md) | A generated report on 180 stored benchmark runs from September 2026. Read the note below first |

## About the benchmark report

The report and the records in `data/scientific_certification` are kept as they were written, because the code and the workbench read them. Two things to know:

- **Its Adult Census scores are too good.** `data/adult_census.csv` holds 1,000 rows taken from the top of a file sorted by capital loss. Every row has a capital loss of 1,762 or more, and 71% are in the higher income group. It is not a random sample, so the AUC of 0.98 says nothing about the full data set.
- Three of the planned real-data areas could not be run. The report says which.
