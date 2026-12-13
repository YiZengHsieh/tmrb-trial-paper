# CARD: Covariance-Additive Riemannian Decoding of multi-finger force from single-finger HD-sEMG

Code for the draft paper *"CARD: Covariance-Additive Riemannian Decoding of Simultaneous
Multi-Finger Force From Single-Finger High-Density EMG for Bionic Hands"* (IEEE TMRB style draft, 2026-12-13).

Inspiration: Y. Yuan *et al.*, "Training Explainable and Effective Multi-DoF EMG Decoder Using
Additive 1-DoF EMG," *IEEE Trans. Med. Robot. Bionics*, 6(3):1212-1219, 2024,
https://doi.org/10.1109/TMRB.2024.3408312. CARD moves the additive idea from the signal domain
to the covariance domain, where independent sources add exactly in expectation.

## Method in one paragraph
Windows of HD-sEMG give spatial covariances. They are compressed to a d-dimensional eigen-subspace,
multi-finger covariances are synthesised as `sum_k C_k - (k-1) * C_rest` from single-finger
(1-DoF) calibration windows, all matrices are mapped to the tangent space at their Karcher mean,
an MLP regresses the five finger forces, and a steady-state Kalman filter smooths the output.

## Layout
```
card/        riemann.py (SPD tools), synth.py (covariance-additive synthesis), decoders.py (CARD + 20 baselines),
             kalman.py (DARE gain, filter), nets.py (CNN-2D), data.py (Hyser loading, metrics)
scripts/     extract_*.py (download from PhysioNet + preprocessing), run_*.py (experiments),
             make_figures.py, make_tables.py, run_all.sh
tests/       unit tests of the math (tangent isometry, Karcher equivariance, additivity, Kalman stability ...)
results/     JSON results produced by the experiments (as used in the paper)
```

## Run
```
pip install -r requirements.txt
pytest -q                      # 8 tests
bash scripts/run_all.sh        # downloads several GB from physionet-open S3 (temporary files are deleted after feature extraction), then runs everything
```
Single steps, for example:
```
python3 scripts/extract_hyser.py --subject 1
python3 scripts/run_hyser.py --subject 1
python3 scripts/make_tables.py
```

## Data (public, PhysioNet)
- Hyser HD-sEMG 2.0.0: https://physionet.org/content/hd-semg/2.0.0/ (Jiang et al., IEEE TNSRE 2021)
- GRABMyo 1.1.0: https://physionet.org/content/grabmyo/1.1.0/ (Pradhan et al., Sci. Data 2022)
- Multimodal Gait Dataset 1.0.0: https://doi.org/10.13026/r0ea-7161 (Katmah et al., 2026)

Data are not redistributed here; the extract scripts download them from `physionet-open.s3.amazonaws.com`.

## Protocols
- Hyser: train on 15 1-DoF trials, test on 30 N-DoF trials (session 1, subjects 1-10).
- GRABMyo: train on day 1, test on days 2 and 3 (participants 1-10, 17 classes).
- Gait: train at 0.5 and 0.75 m/s, test at 1.0 m/s (vertical GRF of both feet).

All 20 comparison methods are re-implementations by us; no third-party pretrained weights are used.
Hyper-parameters were chosen on Hyser subject 1.

## License
MIT for the code. Datasets keep their own PhysioNet licenses.
