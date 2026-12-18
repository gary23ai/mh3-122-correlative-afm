# LLM-Guided Tile Selection for Correlative AFM

Guangyao Chen and Wenhao Yuan · ML for Microscopy Hackathon 3 · Challenge 1.22

[Paper](https://gary23ai.github.io/mh3-122-correlative-afm/Paper.pdf) · [Video with English captions](https://gary23ai.github.io/mh3-122-correlative-afm/) · [Sources and data](SOURCES.md)

Claude Code and Codex alternate in selecting AFM tiles from a menu built from survey contrast, GP predictions and prior measurements. On eight new starts the agent chose 15 alternatives in 46 decisions. It gained one query on wire and missed the third target on fine polymer. We retain GP selection as the default and supply a replay of every decision.

Run python agent/audit.py with Python 3.11+ from the extracted directory. It verifies prompt and response hashes, choice sets, execution and paired comparisons using the standard library. Run python agent/paper.py to check Table 1. Open agent/Replay.html locally for the per-step decisions. No account, model calls, hardware or network access is needed for these checks.

See agent/README.md for live reproduction and the figure script. The sections below document the earlier numerical pipeline and its separate evaluation sets. Their totals use different starting positions from the new LLM comparison.

---

# Finding rough regions with fewer AFM tiles

Learning from acquired tiles during correlative microscopy

Each AFM measurement updates survey alignment and teaches a Gaussian process which areas have high relief. In a replay of four fields with all grid cells available, the third high-relief target was reached after 4, 10, 5 and 5 queries. Both polymer fields improved at their recorded starts. A vertical shift exposed a failure on fine polymer.

## Check the reported results

Run "python check.py" in this directory with Python 3.12. This quick check uses only the standard library and the included measurement summaries in reference/. It recomputes endpoints without the original image files. The raw scans are distributed by the challenge providers.

## Run the analysis from data

[Challenge brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.22_Find%20It%2C%20Measure%20It%3A%20AI-Guided%20Correlative%20Microscopy/1.22_README.md) · [Data source](https://www.dropbox.com/scl/fo/6orwbrak4x9rzu7ra9oow/AO_6vu6x-vV7Pq35u73GOyw?rlkey=rp8pf744c1x9i0fmv44z8eymk&st=3j72kxb2&dl=0)  
Quantum Design USA · Jeff Gardiner and Satyam Ladva

Extract the open-format archives under a common directory containing FusionScope_Hackathon_Brass_Dataset_20261202, FusionScope_Hackathon_Polymer_Dataset_20261202, FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths and Wire_EDS_Supplement_20261215. Exclude proprietary experiments and executable files. The gate uses only purchased AFM pixels for updates. Full-field alignment defines the evaluation footprint and the separate retrospective channel comparison. In tile_evidence.csv, row and col use the original grid and acquired_at is one-based. A blank means the replay never queried the tile. Channel labels are hypotheses. Material contrast uses EDS Cu on brass and wire, or the FIRE soft fraction on polymer as its reference.

Use a fresh extraction on Linux with Bash, Python 3.12 and a CPU. The full workflow writes to results/ and leaves the compact reference untouched. From the directory containing this README, run

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh "/absolute/path/to/extracted/data"
~~~

The last step runs the analysis and checks the regenerated measurements. Use "python check.py results" to repeat the numeric checks. The full analysis uses local files only. No cloud account, instrument, access token or scoring service is needed to run the scripts. Tests on the same data do not measure generalization to new acquisitions.

## Provenance

We developed this project during the hackathon, 15–17 December 2026. The supplied measurements and the published methods cited here predate this analysis. The baseline uses numerical tools. In the additional agent experiments, Claude Code and Codex selected actions during inference through subscription logins. Their decisions are archived in agent/records.

Wenhao Yuan developed the main implementation. Guangyao Chen coordinated the independent replay and additional checks.

The analysis can be checked offline using the bundled results. Python dependencies appear in requirements.txt. Code and data credits are in SOURCES.md.

## Learning experiment

With all 100 cells available, survey ranking reached three of the five target tiles after 4, 14, 7 and 5 measurements across the four fields. The online Gaussian process needed 4, 10, 5 and 5. A control that permuted purchased relief values needed 5, 14, 6 and 13. The gains depend on placement. After a vertical shift of −15% of the search radius, the agent on fine polymer had two hits in 20 queries while the survey ranking had four.

Run python check_learning.py for a quick check of the archived learning results, using only the standard library. See [the implementation, controls and limitations](extension/README.md). Run bash learn.sh with the same data path after the main analysis.

## A single intervention at the first disagreement

Run `python sprint/check.py` offline with Python 3.10 or later. [The paired paths](sprint/paths.json) contain the purchased tile IDs of two controllers, the common prefix's relief ranks and registration scores, and the recorded choice from each agent. The script reconstructs the available state, checks that perturbing future entries leaves it unchanged, replays the selected branch and scores the third hit against [separate evaluation labels](sprint/scoring.json). Neither labels nor unmeasured AFM values enter the decision. A miss within 20 purchases costs 21.

This follow-up replaces whole-field AFM detrending with per-purchased-tile detrending. It compares the continuously re-registered GP with a controller adding a weighted committee of nine survey translations and a neighbor correction. At the first disagreement each agent independently picks one proposed tile and delegates the rest of the run to that controller. This limits decisions to one per trial. The script replays the decisions without regenerating the image registration or invoking a language model.

Across 16 previously studied starts the summed costs for GP, committee, Claude Code and Codex were 141, 139, 134 and 135. Across eight additional starts on the same fields, the costs were 67, 65, 65 and 65. All four reached the target in seven trials. With tile-local evaluation labels, costs were 72, 70, 70 and 70. The single intervention matched the committee on this second panel. Compare methods within a panel because Table 1 uses different offsets and preprocessing.
