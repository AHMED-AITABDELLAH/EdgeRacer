# EdgeRacer motion mapping — first recording session

## Recording and analysis method

- Nine labelled clips were recorded on 2026-12-10, one take per mapping, each about 10 seconds long.
- The phone was used in landscape in the intended driving grip. Exact grip angle and phone orientation were not recorded; the accelerometer's gravity vector therefore varies between takes.
- Both streams measured approximately 100 Hz. The analyzer sorts and aligns each sensor by its phyphox experiment timestamp, then linearly resamples the overlap onto a common 100 Hz grid.
- Hold values below are medians over each clip's final 1 second, relative to the neutral clip's final 1 second. The final second is used because the push-only movement begins late in that clip. Movement peaks are the signed largest absolute deviations from the neutral hold value before that final second.
- Plots and all per-channel measurements are saved in `ml/data_collection/analysis/`. Recreate them from the project root with:

  ```powershell
  python ml\data_collection\analyze_recordings.py
  ```

## Controller and sensor sign conventions

These are controller intent conventions, independent of the phone sensor's axis signs:

| Intent | Steering target | Longitudinal target | Status |
|---|---:|---:|---|
| Neutral | 0 | 0 | Labelled recording |
| Steer left | -1 | 0 | Labelled recording; target sign is a design convention |
| Steer right | +1 | 0 | Labelled recording; target sign is a design convention |
| Pull towards chest | 0 | -1 (brake) | User-confirmed mapping |
| Push away | 0 | +1 (accelerate) | User-confirmed mapping |
| Left + pull | -1 | -1 | Labelled combined recording |
| Right + pull | +1 | -1 | Labelled combined recording |
| Left + push | -1 | +1 | Labelled combined recording |
| Right + push | +1 | +1 | Labelled combined recording |

phyphox reports accelerometer `x/y/z` in m/s², including gravity, and gyroscope `x/y/z` in rad/s, in the phone's body axes. These axes are not renamed to controller directions. Gyroscope values return close to zero during a stationary hold, so they describe movement, not a held steering or pull/push position.

## Measured signatures

Each cell is `(x, y, z)`. `Hold Δacc` and `Hold Δgyro` are measured relative to the final neutral second. `Movement peak gyro` is the signed peak deviation from neutral during the rest of that clip. All values are measurements from a single take and one phone/grip.

| Recorded movement | Intended controller state | Hold Δacc (m/s²) | Hold Δgyro (rad/s) | Movement peak gyro (rad/s) |
|---|---|---:|---:|---:|
| neutral | `(0, 0)` | `(0, 0, 0)` | `(0, 0, 0)` | `(+0.60, -0.38, +0.35)` |
| steer left | `(-1, 0)` | `(-0.18, -3.24, +0.13)` | `(+0.002, +0.024, -0.009)` | `(-0.67, +0.42, +0.44)` |
| steer right | `(+1, 0)` | `(-1.59, +3.71, -0.97)` | `(-0.003, +0.020, -0.001)` | `(-0.28, -0.25, -0.56)` |
| pull | `(0, -1)` | `(-6.54, +0.49, -6.93)` | `(+0.001, +0.007, -0.012)` | `(-0.90, -0.72, +0.46)` |
| push | `(0, +1)` | `(+0.24, +0.13, +2.49)` | `(-0.005, +0.045, -0.018)` | `(+1.09, +1.38, -1.10)` |
| left + pull | `(-1, -1)` | `(-3.42, -4.72, -4.48)` | `(-0.005, +0.022, -0.002)` | `(-0.87, -0.41, +0.63)` |
| right + pull | `(+1, -1)` | `(-5.96, +5.13, -4.41)` | `(+0.004, +0.012, -0.016)` | `(-1.18, -0.99, -0.78)` |
| left + push | `(-1, +1)` | `(-1.71, -6.95, +1.47)` | `(+0.183, +0.038, +0.045)` | `(-0.88, +0.90, +1.23)` |
| right + push | `(+1, +1)` | `(-3.94, +6.75, +0.30)` | `(-0.011, +0.001, -0.011)` | `(-0.76, -0.70, -0.93)` |

The isolated pull and push holds have clearly different accelerometer gravity projections, so the longitudinal gesture has a usable held-position signature in this session. Their stationary gyroscope medians are near zero. The left/right holds also differ strongly on accelerometer `y` (left negative, right positive), while the gyroscope returns to near zero after rotation.

The four combined recordings are not the sum of the isolated hold signatures. For example, isolated left plus pull predicts about `(-6.72, -2.75, -6.80)` m/s² by simple addition, while the recorded left+pull hold is `(-3.42, -4.72, -4.48)`. This likely reflects the phone's orientation/grip changing across takes and means the linear superposition below is only an initial simulator approximation.

## Signal-model coefficients

The first real-versus-synthetic comparison showed that one symmetric hold coefficient per target did not fit the measured pull and push endpoints. The simulator therefore uses a piecewise hold response. For a target at `+1`, `hold_positive` is the measured positive-endpoint delta; at `-1`, `hold_negative` is the measured negative-endpoint delta. Between zero and either endpoint, the corresponding delta scales linearly by target magnitude. Endpoint values assume each labelled movement represents a full normalized target; that scale is not physically calibrated.

| Channel | Steering at -1 (left) | Steering at +1 (right) | Longitudinal at -1 (pull) | Longitudinal at +1 (push) | Steering rate | Longitudinal rate |
|---|---:|---:|---:|---:|---:|---:|
| `acc_x` (m/s?) | `-0.183` measured delta | `-1.590` measured delta | `-6.536` measured delta | `+0.241` measured delta | `0.000` assumed | `0.000` assumed |
| `acc_y` (m/s?) | `-3.236` measured delta | `+3.713` measured delta | `+0.492` measured delta | `+0.129` measured delta | `0.000` assumed | `0.000` assumed |
| `acc_z` (m/s?) | `+0.130` measured delta | `-0.971` measured delta | `-6.929` measured delta | `+2.493` measured delta | `0.000` assumed | `0.000` assumed |
| `gyr_x` (rad/s) | `+0.002` measured delta | `-0.003` measured delta | `+0.001` measured delta | `-0.005` measured delta | `+0.194` measured peak contrast | `+0.999` measured peak contrast |
| `gyr_y` (rad/s) | `+0.024` measured delta | `+0.020` measured delta | `+0.007` measured delta | `+0.045` measured delta | `-0.335` measured peak contrast | `+1.053` measured peak contrast |
| `gyr_z` (rad/s) | `-0.009` measured delta | `-0.001` measured delta | `-0.012` measured delta | `-0.018` measured delta | `-0.503` measured peak contrast | `-0.780` measured peak contrast |

Accelerometer rate coefficients are zero as an **assumption**: these recordings do not separate translational acceleration from gravity/orientation changes well enough to estimate them. Gyroscope rate coefficients use signed peak contrasts from one movement take per direction and assume a full target transition rate of one target unit per second; they are not repeated-trial calibrations.

The simulator's neutral channel baselines come from the neutral clip's final second: `gyro_x/y/z = (-0.0049, +0.0063, +0.0027)` rad/s and `accel_x/y/z = (+9.4114, +0.9070, -2.2066)` m/s². These are **measured for this phone and grip**; simulated per-user bias and noise are added on top.

## Decision and limitations

**The pull/push signature gate passes:** both held positions are distinguishable from neutral in accelerometer channels, so the next stage can proceed with these initial weights while preserving the one-session uncertainty. Before treating the weights as stable, collect repeated clips with the same grip and phone orientation; the combined recordings already show meaningful variation. The analysis does not claim that a static phone position directly measures forward/backward travel—only that these particular pull/push postures produced different sensor signatures.


## Phase 4 synthetic-data validation

- Generated 20 synthetic recordings of 60 seconds each, covering all nine steering/longitudinal combinations. The regression dataset contains 2,380 windows of 100 samples (1 second) with the final 0.2 seconds averaged into each two-value target. Targets remain in [-1, 1] and transition smoothly between states.
- Window counts are balanced across combinations: `LEFT+ACCEL` 276 (11.6%), `LEFT+BRAKE` 269 (11.3%), `LEFT+NONE` 253 (10.6%), `NONE+ACCEL` 254 (10.7%), `NONE+BRAKE` 283 (11.9%), `NONE+NONE` 277 (11.6%), `RIGHT+ACCEL` 279 (11.7%), `RIGHT+BRAKE` 248 (10.4%), and `RIGHT+NONE` 241 (10.1%).
- Visualizations include a full synthetic timeline, isolated and combined target examples, a transition example, target balance/intensity, and one real-versus-synthetic held segment for each recorded movement. They are saved under `ml/training/results/regression/visualization/`.
- The held-segment comparison prompted the piecewise endpoint hold model above. On the selected one-second examples, simulated and measured accelerometer means differ by about 0.07/0.03/0.11 m/s? for pull (`x/y/z`), 0.11/0.09/0.01 m/s? for left steering, and 0.14/0.67/0.28 m/s? for right steering. Push remains less well matched: approximately 1.42/0.16/4.53 m/s? (`x/y/z`). This is consistent with the single take per movement and grip/orientation differences; push and combined-motion responses need repeated recordings before calibration.
- These comparisons check plausible signal ranges and held signatures, not predictive accuracy. The target/signal model is a first prototype for trying a model in the game.

## Phase 5 leakage-safe data split

The 20 recordings were split by recording ID into 14 training, 3 validation, and 3 test recordings using seed 42. No recording ID appears in more than one split, and each split contains all nine target combinations. The 2,380 windows are distributed as 1,666 training, 357 validation, and 357 test windows. Sensor normalization mean and standard deviation are computed from training recordings only and saved with the split at `ml/datasets/processed/regression_split.npz`.
