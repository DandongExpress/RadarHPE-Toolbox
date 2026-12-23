# Sample of mmRadPose

Two short recordings of the mmRadPose dataset, so that the demos and the tutorial run without the full download (71 GB).

| Frames | Recording | Content |
|---|---|---|
| 0 to 59 | `p1_an0_ac9_r0` | participant 1, squats, facing the radar |
| 60 to 119 | `p2_an0_ac3_r0` | participant 2, extension of both arms, facing the radar |

The recordings run at 15 frames per second. Both participants belong to the test set of the split used in this toolbox.

| File | Shape | Content |
|---|---|---|
| `spec.npy` | 120 × 12 × 48 × 48 × 2, float16 | range-Doppler data: antennas, range, Doppler, real and imaginary part |
| `pose.npy` | 120 × 26 × 3, float32 | joints in mm, relative to the hips |
| `rec.npy`, `frame.npy` | 120 | number of the recording and of the frame |
| `info.json` | | names of the recordings |
| `adc_frame.npy` | 12 × 64 × 128 × 2, int16 | raw signal of frame 10: antennas, samples, chirps, real and imaginary part |

Load it with `radarhpe.load_sample()`.

## Source and licence

The data are from **mmRadPose** by Lukas Engel, Jonas Müller, Eduardo Javier Feria Rendon, Eva Dorschky, Daniel Krauss and others: [dataset](https://zenodo.org/records/14738837), [paper](https://doi.org/10.1109/JMW.2025.3535525) (IEEE Journal of Microwaves, 2025).

They are under the [Creative Commons Attribution-ShareAlike 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/) (CC BY-SA 4.0), not under the MIT licence of the code.

**Changes to the original:** the first 60 frames of two recordings were selected. For `spec.npy`, range and Doppler FFT were computed, the first 48 range bins and the 48 Doppler bins around zero were kept, and the values were stored in half precision. The joints were moved so that the hips are at the origin and converted from metres to millimetres. `adc_frame.npy` holds the original samples of the 12 used antennas.
