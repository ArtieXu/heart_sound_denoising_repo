# CirCor-derived murmur profile

`circor_murmur_ar_profile.json` contains AR/LPC coefficients fitted to a small,
clinically diverse subset of the CirCor DigiScope Phonocardiogram Dataset
v1.0.3. Raw CirCor recordings are not redistributed in this repository.

Dataset:

- Oliveira et al., *The CirCor DigiScope Phonocardiogram Dataset*, PhysioNet,
  version 1.0.3, DOI: `10.13026/tshs-mw03`
- License: Open Data Commons Attribution License v1.0

Rebuild the profile with:

```bash
python scripts/build_circor_murmur_profile.py --download
```
