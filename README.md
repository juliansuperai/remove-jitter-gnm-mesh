# Remove Jitter GNM Mesh

Facial captures from [Google’s GNM](https://github.com/google/GNM) can show slight jitter, even when the face is still. I wrote a small Python script to reduce it while keeping fast movements like blinks sharp.

The GIF below plays at ⅓ speed. Watch the grid on the forehead: **raw on the left, stabilized on the right.**

![Slow-motion wink: raw mesh on the left, stabilized mesh on the right](https://github.com/user-attachments/assets/1ea1a84a-0b9a-49cf-837b-0e9b4dd9f7bc)

[▶ Watch the full video in HD (12 seconds)](./demo.mp4?raw=true)

Results from a 10-second capture (300 frames):

📉 **83% less jitter** across 4,281 facial vertices.  
🎯 **98% of vertex adjustments were under 0.33 mm (0.013 inches)**, and subtle details like the brow raise and both quick blinks still peaked on **the exact same frames**.  
⚡ **Cleaned and saved in 1.15 seconds.** No GPU needed.

*Median of 5 runs on a Ryzen 9 9950X, including Python startup, file loading and export.*

Download [`Remove_Jitter_GNM.py`](./Remove_Jitter_GNM.py) and try it on your own capture.

**Compatibility:** Use your own GNM Head v3, Head v4 or OpenXR Head v4 animation. Just keep the original 17,821 vertices in their original order. The cartoon in the video uses a custom setup, not the standalone script.

<details>
<summary>Installation & usage</summary>

For animated mesh exports, use Python 3.10+ with NumPy and SciPy:

```sh
python -m pip install numpy scipy
python Remove_Jitter_GNM.py take.npz
```

The script saves `take_stabilized.npz` next to your original. It also accepts a NumPy `.npy` sequence or a folder of OBJ frames. Supply `--fps` if the frame rate isn't stored and isn't 30. Run `python Remove_Jitter_GNM.py --help` for options.

</details>
