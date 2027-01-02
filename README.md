# Remove Jitter GNM Mesh

[Google GNM](https://github.com/google/GNM) facial meshes can jitter even when the face is still. This Python script reduces that jitter while keeping fast movements like blinks sharp.

![Original demo at one-third speed: raw on the left, stabilized on the right](docs/original-demo.gif)

*Raw on the left, stabilized on the right · ⅓ speed* · [HD video](./docs/demo.mp4?raw=true)

## Jitter reduction

*Durations refer to full clips. Reductions are measured on the full demo, the first second of P5 and 1.73 s of speech.*

| Test | No filter | v1.0 | v1.1 |
| :--- | ---: | ---: | ---: |
| Original Demo (above) · 10 s | 0% | −83.4% | −83.4% |
| The Usual Suspects Footage (P5) · 5 s | 0% | −48.8% | **−66.4%** |
| Fast French Speech (not included) · 6 s | 0% | −58.4% | −58.5% |

![The Usual Suspects lineup with five tracked faces. Character #5 is in pink on the far right.](docs/five-faces.gif)

![Pink P5 mesh, left to right: no filter, v1.0 and v1.1.](docs/lineup.gif)

<sub>Close-up of Character #5 · <em>The Usual Suspects</em> footage</sub>

## Processing time

| Test | Clip Duration | v1.1 |
| :--- | ---: | ---: |
| Original Demo | 10 s | **0.53 s** |
| The Usual Suspects (P5) | 5 s | **0.59 s** |
| Fast French Speech | 6 s | **0.64 s** |

*Median of 5 runs per clip on a Ryzen 9 9950X (CPU only). Includes Python startup, loading the mesh and saving the result. Excludes 3D capture.*

## Changelog

- **v1.1 — Camera distance adaptation**: reduces jitter caused by tracking inaccuracies when faces are far from the camera.
- **v1.0 — Initial release**: reduces jitter in GNM facial meshes.

[Download the script](./Remove_Jitter_GNM.py) · [Installation, demos and measurements](docs/guide.md)

## License

The Python script is licensed under the [MIT License](LICENSE). Demo media and third-party assets are not covered by this license.
