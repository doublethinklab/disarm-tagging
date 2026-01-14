# Automatic Tagging of Foreign Information Manipulation and Interference Incidents with DISARM Tactics, Techniques, and Procedures

This repository contains the data and code for our paper,
which is available here: [https://ieeexplore.ieee.org/document/11343758](https://ieeexplore.ieee.org/document/11343758).

To cite this paper:

## Dataset

In the `data/incidents` folder, you will find each incident as a `json` file.
The function `disarm.datasets.load_dataset()` will load the data into a 
pre-defined data structure.

## Reproducing our results

You can build the docker image, and then run `disarm.evaluation.run_all_experiments()`.

## Issues

For any issues, please open an issue on this repository.

## Citing our work

```bibtex
@ARTICLE{11343758,
  author={Niven, Timothy Stephen and Li, Cheng-Te},
  journal={IEEE Access}, 
  title={Automatic Tagging of Foreign Information Manipulation and Interference Incidents with DISARM Tactics, Techniques, and Procedures}, 
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Tagging;Ontologies;Voting;Interference;Europe;Computer security;Forensics;Computer science;Annotations;Systematics;Natural language processing;Knowledge representation;Large language models},
  doi={10.1109/ACCESS.2026.3652539}}
```
