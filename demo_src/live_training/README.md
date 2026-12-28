# Live training: learning curves in the browser while the net trains

Two programs:

- **`train_live`** (C++, `train_live.cpp`) trains an autoencoder of fully connected layers on images from the outside
  in (`DeepAutoEncoder::incrementalTrain`). After every epoch it appends one line of JSON with the error to a log file.
- **The viewer** (`viewer/`, Python) follows such log files and shows the learning curves in a web browser: error over
  epochs, on a logarithmic axis, redrawn every second. A small backend (`server.py`, FastAPI) reads the files, the page
  (`static/index.html`) draws them with plotly.

The two only share the log file. So the viewer can be started before, during or after a training, and it also shows
runs of another computer if their log files are copied or the viewer's port is forwarded.

## Run it

Build and install N++2 with its demos (see the README of the library). Then, from `examples/carrera`:

```bash
../../bin/train_live images.list --threads 8 --log run.jsonl
```

In a second terminal, with [uv](https://docs.astral.sh/uv/) installed:

```bash
cd demo_src/live_training/viewer
uv run server.py ../../../examples/carrera/run.jsonl
```

Open <http://127.0.0.1:8050>. The first start downloads the viewer's three packages; the page itself needs no internet,
plotly comes from the installed package.

The viewer can also start the training itself, and stops it when it is stopped:

```bash
uv run server.py run.jsonl -- ../../../bin/train_live ../../../examples/carrera/images.list --log run.jsonl
```

(The image list holds paths relative to `examples/carrera`, so start this from there or use a list of full paths.)

## Several runs at once

Give the viewer a directory instead of a file. Every `*.jsonl` file in it is one run with its own colour, also files
that appear later. The eight latest runs are shown.

```bash
uv run server.py ~/runs/
```

Solid lines are the errors on the images trained on, dotted lines with points those on the images not trained on,
thin dashed lines those of the outer layers without the new pair (see `mse_outer` below).
The stages of one run are marked in the chart: a dotted line where a stage starts, a grey band for its warm-up. Click
a run in the table to mark its stages.

## Checkpoints: try the innermost layers several ways

`--save-checkpoints <prefix>` saves the autoencoder after every stage as `<prefix>.stage<n>.net`. A later run takes the
weights of such a file (`--load`) and goes on with the next stage (`--first-stage`). The outer layers are then trained
once, and the last pair of layers can be put in with different settings:

```bash
../../bin/train_live images.list --recipe modern --save-checkpoints base --log runs/base.jsonl
../../bin/train_live images.list --recipe modern --load base.stage2.net --first-stage 3 \
    --last-warmup 100 --last-epochs 1900 --last-warmup-rate 1e-4 --last-rate 1e-5 --log runs/gentle.jsonl
```

`--last-warmup-rate` is the learning rate while only the two new layers learn, `--last-rate` the one while all layers
learn. Epochs are counted through all stages, so the curve of the second run starts where the stage starts in the first.

`train_live --help` lists all options.

## The log file

One JSON object per line, written out at once:

| `type`      | when                 | fields                                                                               |
|-------------|----------------------|--------------------------------------------------------------------------------------|
| `run`       | at the start         | `name`, `recipe`, `units`, `train`, `test`, `updates`, `threads`, `rate`, `stages`   |
| `stage`     | when a stage starts  | `stage`, `epoch`, `code`, `layers`, `warmup_epochs`, `epochs`, `warmup_rate`, `rate`, optional `label` |
| `epoch`     | after every epoch    | `epoch`, `stage`, `warmup`, `mse`                                                    |
| `test`      | every few epochs     | `epoch`, `stage`, `mse_test`, `mse_outer`, `seconds`                                 |
| `stage_end` | when a stage ends    | `stage`, `epoch`, `mse`, `mse_test`                                                  |
| `done`      | at the end           | `epoch`, `mse`, `mse_test`, `seconds`                                                |

`mse` is the mean squared error per pixel on the images trained on, `mse_test` on those not trained on. `mse_outer`
(from the second stage on) is the error on the images not trained on of the autoencoder without the two new layers
of the stage: what the layers of the earlier stages alone still reconstruct. It stays where it is during the warm-up
and shows afterwards whether these layers keep what they have learned. The `mse` of an
epoch is measured while the epoch trains, so it belongs to the weights before the epoch. Any program that writes such
lines can be followed by the viewer.
