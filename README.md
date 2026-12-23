# Analysis code: Facial Expression as an Objective Marker of Emotional Arousal

This repository contains the Python analysis scripts for the manuscript *"Facial Expression as an Objective Marker of Emotional Arousal: A Multi-Method Validation on the MOVERS Dataset"* (Zhou & Sun, Behavior Research Methods).

The scripts perform chunked parsing of the MOVERS multimodal recordings, within-participant standardisation, segment-level feature aggregation, and three out-of-sample validation schemes (segment-level LOSO, mixed-effects LOPO, and nested participant-grouped LOPO), including participant-block permutation tests and figure generation.

## Data

The analysis uses the publicly available MOVERS dataset (Version 1.0.0), deposited at PhysioNet by Nijjar et al. (2026).

Dataset URL: https://physionet.org/content/movers/1.0.0/
Dataset DOI: https://doi.org/10.13026/p61j-pt17
License: CC BY-NC-SA 4.0

Download and extract the dataset to a local directory (for example `MOVERS_data_1.0.0/`), so that it contains `participant_data_dictionary.csv`, `stimuli_list.csv`, `ground_truth_all_participants.csv`, and `Participant_Data/`. The raw dataset is approximately 13 GB and is not included here.

## Requirements

Python 3.10 or later. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Running the analysis

Run the five scripts in order from this directory. All outputs are written to `outputs/`.

```bash
python3 movers_pipeline.py --data-dir /path/to/MOVERS_data_1.0.0 --out-dir outputs
python3 segment_regression.py
python3 mixed_effects_regression.py
python3 nested_lopo_cv.py
python3 build_lopo_comparison.py
```

`movers_pipeline.py` produces `outputs/segment_features.csv`, `outputs/quality_summary.csv`, correlation and contrast tables, overview figures, and an HTML overview report. The remaining scripts read `outputs/segment_features.csv` and write results and figures into `outputs/segment_regression/`, `outputs/mixed_effects/`, `outputs/nested_lopo/`, and `outputs/lopo_comparison/`.

Optional settings:
- `movers_pipeline.py --limit-participants N` processes only the first N participant files (for testing).
- `MOVERS_N_PERM` overrides the number of label permutations used by `segment_regression.py` (default 300).

Random seed is fixed to 42 in the scripts that use resampling.

## License

These analysis scripts are derivative works of the MOVERS dataset and are released under the same terms, CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/

## Citation

If you use this code, please cite the MOVERS dataset and the accompanying manuscript:

Nijjar, A., Freitas-Mendes, T., Falaschi, D., et al. (2026). MOVERS: MultimOdal responses to emotional Video stimuli and self-rEportS (Version 1.0.0) [Dataset]. PhysioNet. https://doi.org/10.13026/p61j-pt17

Zhou, L., & Sun, W. Facial Expression as an Objective Marker of Emotional Arousal: A Multi-Method Validation on the MOVERS Dataset. Behavior Research Methods.

## Authors

Liping Zhou (First author), Outpatient Department, Guangdong Women and Children Hospital, Guangzhou, China.
Weiguo Sun (Corresponding author), Department of Anesthesiology, Guangdong Women and Children Hospital, Guangzhou, China; ORCID: https://orcid.org/0009-0008-6268-9671

## AI use disclosure

Generative AI tools were used to assist with data-analysis scripting, statistical implementation checks, language editing, and preparation of tables and figures. The authors reviewed and verified all AI-assisted outputs and take full responsibility for the analyses and the final manuscript.
