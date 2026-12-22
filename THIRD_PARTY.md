# Attribution and changes

## Action Segment Refinement Framework

The [upstream repository](https://github.com/yiskw713/asrf/tree/9623f1e8d9a1171333a4eeb65d190997b6c44a95) accompanies Ishikawa, Kasai, Aoki and Kataoka, [Alleviating Over-Segmentation Errors by Detecting Action Boundaries](https://doi.org/10.1109/WACV48630.2021.00237), WACV 2021. The pinned revision is `9623f1e8d9a1171333a4eeb65d190997b6c44a95`. The [original MIT text](third_party/ASRF_LICENSE.txt) retains the copyright notice for yiskw713 (2020).

- [Network definitions](implementation/_asrf_model.py) retain three class bodies from [libs/models/tcn.py](https://github.com/yiskw713/asrf/blob/9623f1e8d9a1171333a4eeb65d190997b6c44a95/libs/models/tcn.py). The file includes a licence header and only the imports and classes needed by the example.
- [Boundary decoding](implementation/_asrf_decode.py) adapts the peak and majority procedure from [libs/postprocess.py](https://github.com/yiskw713/asrf/blob/9623f1e8d9a1171333a4eeb65d190997b6c44a95/libs/postprocess.py). It handles single rows and physical gaps, converts logits stably and resolves vote ties by summing probabilities before choosing the smallest class index.
- The artificial signals and network coefficients in [the forward example](forward_example.py) are demonstration inputs created for this repository. No weights from an upstream or field model are included.

The [provenance file](provenance.json) records the upstream fingerprints, retained project code and extracts. NumPy, SciPy, pandas and PyTorch are separate runtime dependencies. See the [project licence](LICENSE) and [scope of the grant](RIGHTS.md).
