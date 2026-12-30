# Colab Frames

Render a WebGL2 shader at exact timestamps on a Colab T4. Bring back the PNGs, check the pixels and release the runtime.

| 0.00 s | 0.65 s | 1.30 s |
| :---: | :---: | :---: |
| ![Orbit at zero seconds](reference/frame-00.png) | ![Blue ring crossing the foreground](reference/frame-01.png) | ![Orbit at the last sample](reference/frame-02.png) |

I wanted to answer a simple question while working on browser graphics. Would a second machine draw the same scene at exactly the same instant? Orbit uses time directly, so it can jump straight to a frame without playing the animation.

## Try it offline

Clone this repository and open a terminal in its root. With Python 3.11 or newer, run

```sh
python frames.py verify
```

This checks the shader and all three saved PNGs against [run one](reference/report.json) and [run two](reference/repeat.json). No dependencies or account are needed.

```text
report.json     T4  3/3 PNGs match  40.781s including shutdown
repeat.json     T4  3/3 PNGs match  38.328s including shutdown
```

These are recorded end-to-end times from two separate T4 sessions at 640 × 360. The images above are the actual outputs. Matching hashes describe these two runs. Other browser or driver versions can change the pixels.

## Render your own shader

**Live rendering spends Colab compute units.** Use a fresh Python environment and an account with an existing balance. Install the pinned [Colab CLI](https://github.com/googlecolab/google-colab-cli) in that same environment, sign in using its instructions, then check readiness.

```sh
python -m pip install -r requirements.txt
colab usage
python frames.py check
```

With both checks true, choose a new output folder and run

```sh
python frames.py render --shader orbit.frag --times 0,0.65,1.3 --size 640x360 --out out/orbit
```

Open `out/orbit/frame-01.png` and look for `reference_match` in `out/orbit/report.json`. This comparison appears only for matching inputs. A new render needs a new folder.

- Supply one trusted UTF-8 fragment shader up to 64 KiB with `void mainImage(out vec4 color, in vec2 pixel)`. The worker supplies `iTime` and `iResolution`. See [Orbit](orbit.frag).
- Choose one to six times in seconds, each from 0 to 3600. Maximum resolution is 1920 × 1080 with a 2.2 million pixel budget across the batch.
- The client sends the shader, settings and [renderer](render.py) to the VM. It uses the CLI's local sign-in and installs the browser and supporting libraries on the disposable VM. It checks for hardware acceleration, a repeated draw, image sizes and hashes.
- The launcher refuses to start if another runtime is active. It requests shutdown in a finally block and checks the assignment list. After an interruption, use `colab sessions` and match the printed session alias before running `colab stop -s ALIAS`. Confirm the session is gone. Keep session logs private.

The launcher uses version-specific CLI internals. A different VM image or NVIDIA driver may need updated, verified package hashes. Run `python -m unittest -v` for offline regression tests. The mocked assignment tests require the CLI package.
