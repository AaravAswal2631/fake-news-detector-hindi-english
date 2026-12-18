# Calibration and the Uncertain band

tau is the smallest confidence at which the answered *validation* texts reach 95% accuracy. Below tau the app says "Uncertain". T = temperature fitted on validation. ECE: 0 is perfectly calibrated.

## single (muril_seed42)

Temperature T = 1.604; tau = 0.675 (raw), 0.61 (after temperature).

| data | n | accuracy | mean confidence | ECE raw | ECE after T | confident (>=0.9) and wrong | error-detection AUC | answered at tau | accuracy when answered | macro-F1 when answered |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 5722 | 0.946 | 0.988 | 0.043 | 0.031 | 0.046 | 0.869 | 0.993 | 0.949 | 0.949 |
| liar2 | 15616 | 0.650 | 0.954 | 0.304 | 0.251 | 0.287 | 0.666 | 0.965 | 0.656 | 0.563 |
| isot | 38314 | 0.512 | 0.972 | 0.460 | 0.414 | 0.449 | 0.756 | 0.980 | 0.513 | 0.422 |
| xfact_hi | 1156 | 0.944 | 0.987 | 0.044 | 0.036 | 0.044 | 0.801 | 0.997 | 0.946 | - |

Threshold sweep: share of texts answered / accuracy on those (a stricter tau gives up coverage; does accuracy rise?)

| tau | test | liar2 | isot | xfact_hi |
|---|---|---|---|---|
| 0.5 | 1.00 / 0.946 | 1.00 / 0.650 | 1.00 / 0.512 | 1.00 / 0.944 |
| 0.7 | 0.99 / 0.949 | 0.96 / 0.657 | 0.98 / 0.513 | 1.00 / 0.946 |
| 0.9 | 0.98 / 0.953 | 0.88 / 0.673 | 0.93 / 0.519 | 0.97 / 0.955 |
| 0.95 | 0.97 / 0.959 | 0.81 / 0.687 | 0.90 / 0.527 | 0.96 / 0.961 |
| 0.99 | 0.90 / 0.973 | 0.48 / 0.766 | 0.67 / 0.622 | 0.88 / 0.975 |
| 0.995 | 0.47 / 0.990 | 0.01 / 0.716 | 0.00 / 0.550 | 0.00 / 0.000 |
| 0.999 | 0.00 / - | 0.00 / - | 0.00 / - | 0.00 / - |

## ensemble (mean of 6)

Temperature T = 1.398; tau = 0.5 (raw), 0.5 (after temperature).

| data | n | accuracy | mean confidence | ECE raw | ECE after T | confident (>=0.9) and wrong | error-detection AUC | answered at tau | accuracy when answered | macro-F1 when answered |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 5722 | 0.953 | 0.974 | 0.026 | 0.011 | 0.025 | 0.895 | 1.000 | 0.953 | 0.952 |
| liar2 | 15616 | 0.651 | 0.907 | 0.257 | 0.225 | 0.212 | 0.656 | 1.000 | 0.651 | 0.571 |
| isot | 38314 | 0.480 | 0.958 | 0.477 | 0.453 | 0.429 | 0.745 | 1.000 | 0.480 | 0.371 |
| xfact_hi | 1156 | 0.949 | 0.970 | 0.026 | 0.009 | 0.021 | 0.883 | 1.000 | 0.949 | - |

Error detection using how much the six models agree instead of confidence (AUC): test 0.879, liar2 0.648, isot 0.731, xfact_hi 0.896

Threshold sweep: share of texts answered / accuracy on those (a stricter tau gives up coverage; does accuracy rise?)

| tau | test | liar2 | isot | xfact_hi |
|---|---|---|---|---|
| 0.5 | 1.00 / 0.953 | 1.00 / 0.651 | 1.00 / 0.480 | 1.00 / 0.949 |
| 0.7 | 0.97 / 0.963 | 0.87 / 0.673 | 0.95 / 0.485 | 0.96 / 0.962 |
| 0.9 | 0.92 / 0.973 | 0.71 / 0.702 | 0.87 / 0.505 | 0.91 / 0.977 |
| 0.95 | 0.91 / 0.976 | 0.67 / 0.710 | 0.84 / 0.514 | 0.89 / 0.981 |
| 0.99 | 0.87 / 0.984 | 0.51 / 0.751 | 0.75 / 0.555 | 0.84 / 0.983 |
| 0.995 | 0.80 / 0.990 | 0.28 / 0.829 | 0.54 / 0.658 | 0.73 / 0.993 |
| 0.999 | 0.00 / - | 0.00 / - | 0.00 / - | 0.00 / - |
