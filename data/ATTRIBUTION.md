# Catalogue provenance and licences

The original analysis software is licensed under the MIT License in the repository root. Catalogue data retain the terms of their sources.

## CAPfr catalogue slices

The 13 files with identifiers beginning FORGE, PNR, SSFS or St1 are processed magnitude arrays from Ryan Schultz's CAPfr repository, commit `9341d21ef76e06af322cae633544c78d87e6b55f`:

https://github.com/RyanJamesSchultz/CAPfr

Source study: Schultz et al., “The bound growth of induced earthquakes could de-risk hydraulic fracturing,” Communications Earth & Environment 6, 995 (2025), https://doi.org/10.1038/s43247-025-02881-2.

The source repository provides GPL-3.0-or-later terms. The source licence is reproduced in `licenses/CAPfr-GPL-3.0.txt`, and these derived catalogue files retain those terms. Source data and their original processing are available at the fixed repository commit. Conversion here preserves each chronologically ordered magnitude array, removes nonfinite values and records original one-based indices. The analysis then applies the source-specific cutoff. Some slices overlap.

## Basel and Decatur

`Basel.csv` and `Decatur.csv` are chronological conversions of the two RealTimeMonitoring examples in Linxuan Li's “Script for Li et al. (2026): Large-magnitude events unlikely in induced earthquake sequences,” CaltechDATA, https://doi.org/10.22002/c85b2-td293.

Source study: Li, Im and Avouac, “Large-magnitude events unlikely in induced earthquake sequences,” Nature Communications 17, 4192 (2026), https://doi.org/10.1038/s41467-026-72219-9.

The repository metadata specifies CC0 1.0: https://creativecommons.org/publicdomain/zero/1.0/. The converted files preserve reported magnitudes and stable timestamp order. Source cutoffs are 0.7 for Basel and −0.6 for Decatur.

`source_provenance.json` records source archive hashes and transformations. `catalogue_metadata.json` records file hashes, cutoffs, sample counts and original magnitude maxima. `catalogues/*.csv` contains `original_index,magnitude` columns. The selected streams contain 34,105 entries across 15 slices; this count includes related subsets and is not a count of distinct earthquakes.
