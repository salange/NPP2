# N++2

## History

| Year | |
| --- | --- |
| 1994 | Martin Riedmiller writes n++, a simulator for multi-layer perceptrons that learn with his Resilient Propagation (RProp). |
| 2007–2010 | N++2 is developed by Sascha Lange on the basis of n++ at the University of Osnabrueck, Institute of Cognitive Science, and the University of Freiburg, to train deep autoencoder networks and to use them in real time. With its help the first visual deep reinforcement learning control policies were created. The present code base was started in April 2009. |
| 2011 | N++2 is published on GitHub under the BSD licence. |
| 2012–2014 | Small fixes by Julian Schmid and Manuel Blum. |
| 2026 | Modernization. First only what current compilers need (CMake 3.10 or newer, C++17). Then four changes that make the training 51 to 63 times faster, each of them a switch. Then the update rule Adam, ReLU units and Glorot's starting weights. Then convolution layers with channels, also with receptive fields, and a cross-entropy layer for whole batches. See below. |

## Versions

This is the modernized version. To use the original version, check out one
of these two tags:

| Tag | |
| --- | --- |
| `original-version` | N++2 exactly as it was since 2014. |
| `original-modern-compiler-version` | The original version with only the changes necessary to compile it now. The same code, the same algorithms, the same speed. |

```sh
git checkout original-version
```

The first modernized version is tagged `modernized-version`.

## What it is

N++2 is a multi-threaded neural network simulator for simulating large
neural networks with millions of weights. During the training procedure,
it makes heavy use of multi-core CPUs using several threads for propagating
multiple training patterns in parallel. Relying on CBLAS calls where
appropriate, n++2 is also able to benefit of a CPU's SIMD-capabilities.

N++2 is able to speed-up training of "simple" multi-layer perceptrons with
only one or two hidden layers and a few hundred connections. But its main
purpose is to simulate huge neural networks with a number of hidden layers
and up to millions of weights in a "deep learning" setting. For this
purpose, n++2 offers additional facilities for constructing symmetric
autoencoder neural networks, easy layer-wise pre-training and for arranging
neurons in two-dimensional layers (helpful for processing images). Besides
fully connected layer types n++2 also comes with an implementation of sparse
connection structures, including receptive fields and shared-weights. Thus,
n++2 can also be used to simulate LeCun's convolutional neural networks and
to combine these sparse techniques with deep learning and layer-wise
pretraining.

N++2 uses Martin Riedmiller's Resilient Propagation (RProp) for fast and
reliable training of the neural networks. N++2 builds on Riedmiller's
original (non-parallel) implementation n++ and uses mainly the same interface
(API) to the "simulator core", although the internal structure of the neural
networks in n++2 is different. On a dual quad-core CPU with two threads
per core (16 threads in parallel) n++2 is about 27 times faster than the
original n++.

## Faster training

Since December 2026 the training is 51 to 63 times faster than n++2 itself
was before. Four changes brought this. Each of them is a switch, so that the
old behaviour can be set again and every combination can be compared. The
defaults are the fast settings:

```text
Step                             Switch                     Default  As before
-------------------------------  -------------------------  -------  ---------
1. 32 bit instead of 64 bit      cmake -DNPP2_DOUBLE=       OFF      ON
2. Whole matrices: several       Net::batchRows             128      1
   patterns per BLAS call
3. Weight update in threads      Net::threadedUpdate        true     false
4. No derivative for the net's   Net::skipInputDerivative   true     false
   input during training
```

Seconds per training epoch, each step on top of the one before:

```text
                                 4800-512-64-1          4800-512-64-512-4800
                                 seconds  step  total   seconds  step  total
-------------------------------  -------  ----  -----   -------  ----  -----
n++2 as it was                   2.18           1x      4.69           1x
1. 32 bit                        1.08     2.0x  2.0x    2.33     2.0x  2.0x
2. Whole matrices                0.076    14x   29x     0.158    15x   30x
3. Weight update in threads      0.051    1.5x  43x     0.109    1.4x  43x
4. No derivative for the input   0.035    1.5x  63x     0.093    1.2x  51x
PyTorch 2.14, 32 bit, same CPU   0.053                  0.187
```

Measured with 48 threads on an AMD EPYC 9B45, linked to OpenBLAS 0.3.20
with its AVX-512 kernel and one BLAS thread per n++2 thread: fully connected
layers of logistic units, RProp with all 9,722 patterns of 4,800 inputs per
step. All settings learn the same curve. The times are medians over 5 to 59
epochs. Compiling n++2 with -march=native changes nothing.

- Whole matrices need an optimized BLAS library that knows the processor.
  OpenBLAS 0.3.20 does not know the EPYC 9B45 and falls back to a kernel
  without AVX. Then all four steps together bring only 25x (0.090 s) and
  21x (0.228 s). OPENBLAS_CORETYPE=SKYLAKEX selects the AVX-512 kernel used
  above, HASWELL the AVX2 kernel (0.047 s and 0.123 s). OPENBLAS_VERBOSE=2
  shows which kernel is in use. With the reference BLAS the four steps bring
  4x (0.62 s) and 3.2x (1.51 s).
- Net::batchRows must be set before the layers are created. Every thread
  keeps that many patterns per layer in memory. 64 patterns are about 30 %
  slower than 128, 256 are 7 to 8 % faster, more bring nothing.
- A program must be compiled with the same NPP2_DOUBLE as the library.
  Programs built by cmake together with the library get it from the target
  npp2.
- The sparse layer types with a list of connections
  (IndividuallyConnectedLayer, ConvolutionLayer, InvertedLayer) still
  propagate one pattern after the other, and Net::test does as well.

## The update rule Adam

Since December 2026 n++2 also has the update rule Adam (Kingma and Ba) besides
RProp. Unlike RProp it also learns with several updates per epoch:

```cpp
FTYPE params[MAX_PARAMS] = {0.001};   // learning rate, then beta1, beta2
                                      // and epsilon. 0: the usual value
net.setUpdateFunc(NPP_ADAM, params);  // NPP_RPROP is the default
net.train(&pattern, threads, false, &errorFunction, numMiniBatches);
```

Net::train takes the patterns of a mini-batch in the order of the pattern
set: shuffle the set between the epochs. On the 4800-512-64-1 net from above,
which learns the depth of a hand in mm, with a rate of 0.001:

```text
Update rule and                         seconds    Validation error
patterns per update            Threads  per epoch  below 40 mm after
-----------------------------  -------  ---------  -------------------
RProp, all 9,722               48       0.035      189 epochs, 6.6 s
Adam, all 9,722                48       0.035      not in 200 epochs
Adam, 2,048                    24       0.057      not in 30 epochs
Adam, 512                      12       0.130      not in 30 epochs
Adam, 128                      12       0.588      12 epochs, 5.5 s
```

After 30 epochs with 128 patterns per update the validation error is 35 mm
(31 mm at its best); RProp ends at 39 mm after 200 epochs. On the
4800-512-64-512-4800 autoencoder Adam with 128 patterns per update is below
30 grey levels after 4 epochs and 3.4 s and at 19 after 30 epochs; RProp
needs 53 epochs and 4.9 s and ends at 26 after 60 epochs.

- Small mini-batches want fewer threads: every thread sums the derivatives
  of all weights for its part of each mini-batch, which costs more than it
  brings when that part is only a few patterns. With 128 patterns per
  update an epoch takes 0.59 s with 12 threads and 1.13 s with 48.
- With mini-batches the threads now share exactly the patterns of each
  mini-batch. N++2 used to let thread i go on for i more patterns, so that
  patterns at the border were also used in the next mini-batch.
- Net::saveNet writes the update rule, so a loaded net keeps it.

## ReLU units and Glorot's starting weights

Since December 2026 n++2 also has rectified linear units (ReLU) and the
starting weights of Glorot and Bengio:

```cpp
net.setLayerActivationFunction(layer, NPP_RELU);  // the default stays
                                                  // NPP_LOGISTIC
net.initWeights();                    // Glorot's weights, the default
net.initWeights(NPP_UNIFORM, 0.02);   // evenly from -0.02 to 0.02, as
                                      // n++2 always did
```

Glorot's weights are drawn evenly from a range that shrinks with the sizes
of the two layers a weight connects, +-sqrt(6 / (units before + units
after)), and all biases start at zero. Programs that call
initWeights(0, range) keep the even range: 0 is NPP_UNIFORM.

On the two nets from above, with RProp on all patterns and 48 threads. The
autoencoder keeps logistic units in its output layer:

```text
4800-512-64-1                    seconds    Validation error
Hidden units, starting weights   per epoch  below 40 mm after
-------------------------------  ---------  -------------------
logistic, evenly from +-0.02     0.035      189 epochs, 6.6 s
logistic, Glorot                 0.035      123 epochs, 4.3 s
ReLU, evenly from +-0.02         0.035      114 epochs, 3.9 s
ReLU, Glorot                     0.035      100 epochs, 3.5 s
```

```text
4800-512-64-512-4800             seconds    Validation error
Hidden units, starting weights   per epoch  below 30 after
-------------------------------  ---------  -------------------
logistic, evenly from +-0.02     0.092      53 epochs, 4.9 s
logistic, Glorot                 0.092      30 epochs, 2.8 s
ReLU, evenly from +-0.02         0.092      50 epochs, 4.6 s
ReLU, Glorot                     0.092      13 epochs, 1.2 s
```

- An epoch with ReLU units takes as long as one with logistic units: the
  time goes into the matrix products, not into the units. What ReLU units
  and Glorot's weights save are epochs.
- With Adam on 128 patterns per update the autoencoder with ReLU units and
  Glorot's weights is below 30 after the first epoch (0.85 s) and at 16
  after 30 epochs; with logistic units and the even range it needs 4 epochs
  (3.4 s) and ends at 19.
- These are single runs. On the depth net with Adam the four settings end
  between 29 and 37 mm after 30 epochs, in no clear order.

## Convolution layers with channels

Since December 2026 n++2 also has a convolution layer with channels, the
ChannelConvolutionLayer: a layer of several maps of the same size, where
every kernel spans all maps of the layer before. The ConvolutionLayer lays
the outputs of several kernels side by side in one map, and the next layer's
kernels run across them; it stays as it is.

```cpp
net.addLayer(new FullyConnectedLayer::FullyConnectedLayerArguments(
               80, 60 * 3), true);     // input: 3 maps of 80 x 60 below
                                       // each other
typedef ChannelConvolutionLayer::ChannelConvolutionLayerArguments Maps;
net.addLayer(new Maps(8, 5, 1, 3), true);   // 8 maps, 5 x 5 kernels, step
                                            // 1, on 3 maps: 76 x 56
net.layers[1]->connectLayer(net.layers[0]);
net.addLayer(new Maps(16, 3, 2, 8), true);  // step 2 halves them: 37 x 27
net.layers[2]->connectLayer(net.layers[1]);
net.addLayer(new Maps(4, 1, 1, 16), true);  // 1 x 1 kernels: 16 maps
                                            // become 4
net.layers[3]->connectLayer(net.layers[2]);
```

- A kernel is only placed where it lies completely on the map, every step
  units: maps of w columns give (w - kernel) / step + 1 columns. Steps
  reduce the size of the maps, kernels of size 1 their number. There is no
  pooling.
- With a border the kernels also reach over the edge of the map by half
  their size, and the part beyond the edge is cut off: w columns give
  (w - 1) / step + 1 columns, so a step of 1 keeps the size. This is what
  the ConvolutionLayer calls overBoundary.
- Without shared weights every place of a kernel has its own weights: the
  layer is a layer of receptive fields. Both are arguments of the layer:

  ```cpp
  // 8 maps, 5 x 5, step 1, on 1 map, a bias per map, NPP_AUTO,
  // no shared weights (receptive fields), with a border
  net.addLayer(new Maps(8, 5, 1, 1, true, NPP_AUTO, false, true), true);
  ```
- For decoders the layer is built "transposed": the same connections, used
  from the small maps to the large ones. The ChannelConvolutionNetGenerator
  builds autoencoders whose decoder mirrors the encoder:

  ```cpp
  ChannelConvolutionNetGenerator generator(80, 60, 1, threads);
  generator.addConvolution(8, 5, 1);    // maps, kernel, step
  generator.addConvolution(16, 3, 2);
  generator.addHidden(256);             // fully connected, before the code
  Net* net = generator.generateNet(32); // 32 units in the code layer
  ```

  Such nets can be pretrained layer by layer with the DeepAutoEncoder.
- The layer has no list of connections. It either loops over the rows of
  the maps (NPP_LOOPS) or unfolds the inputs under all places of a kernel
  into a matrix and calls one BLAS matrix product (NPP_MATRIX). Left alone
  (NPP_AUTO) it takes the matrix product from 32 weights per kernel (maps
  before times kernel size squared) and 8 maps on. The matrix product needs
  that many values per place of a kernel as memory, for each thread.
- All layers now apply their activation function to a whole layer in one
  loop instead of through a pointer per unit. The values are the same.

The ConvolutionNetGenerator builds its nets of these layers now: kernels
become maps, layers without shared weights layers of receptive fields,
kernels over the boundary a border, and the inverted layers transposed
layers. With `generator.useListLayers = true` it builds the ConvolutionLayers
and InvertedLayers it built before.

- With one kernel and sizes that the steps divide, both nets calculate the
  same up to rounding: the tests compare them, layer by layer and as whole
  nets.
- With several kernels the nets differ: the outputs of the kernels are maps
  of their own now, and the next layer's kernels span all of them.
- Where a step does not divide the size of a map, the ConvolutionLayer adds
  a kernel at the far edge and the ChannelConvolutionLayer does not.
- Nets that were saved before hold their sparse layers as lists of
  connections. They load and work as they always did, at the speed they
  always had: the layers with lists are untouched. The tests load two nets
  saved by the original n++2 and compare their answers. Nets of the new
  layers need this version of n++2 to be loaded.

Two build options belong to it:

| Option | |
| --- | --- |
| `cmake -DNPP2_NATIVE=ON ..` | Compile with -O3 -march=native. The loops get up to 4 times faster (see below), but the library then only runs on processors of that kind. |
| `cmake -DNPP2_AUTO_MATRIX=OFF ..` | NPP_AUTO always takes the loops. For the reference BLAS, whose matrix product is slower than the loops. |

Milliseconds for one pattern, forward and backward, one thread (kernels of
5 x 5 on maps of 80 x 60 and 76 x 56, of 3 x 3 on maps of 37 x 27 and
18 x 13):

```text
                             Connection  Loops  Loops   Matrix
Layer                        list        -O2    native  product
---------------------------  ----------  -----  ------  -------
1 map to 1, 5 x 5            0.34        0.14   0.038   0.15
1 map to 8, 5 x 5            2.75        0.99   0.30    0.34
8 maps to 16, 5 x 5          -           12.9   2.90    2.33
8 maps to 16, 3 x 3, step 2  -           1.50   1.16    0.29
16 maps to 32, 3 x 3         -           4.54   1.61    0.68
32 maps to 64, 3 x 3         -           4.34   2.16    0.45
32 maps to 8, 1 x 1          -           0.092  0.042   0.024
```

Seconds per epoch for autoencoders on 9722 grey images of 80 x 60 with 48
threads, RProp on all patterns, built with -DNPP2_NATIVE=ON:

```text
Net                                                     seconds
------------------------------------------------------  -------
ConvolutionLayer, 1 kernel: 5 x 5 with steps 1, 2, 2    0.50
The same three layers as ChannelConvolutionLayer        0.069
8-16-32-8 maps (5 x 5, 3 x 3 step 2, 3 x 3 step 2,
  1 x 1), 990 000 weights: loops                        2.05
The same, matrix product                                0.75
The same, chosen by the layers                          0.72
The same with ReLU units                                0.63
```

Receptive fields, where every connection has a weight of its own, with
fields of 5 x 5 on a map of 80 x 60, in milliseconds for one pattern as
above, and the autoencoders of the ConvolutionNetGenerator (three sparse
layers with steps 1, 2 and 2, one kernel) in seconds per epoch:

```text
                                 Connection  ChannelConvolution-
Layer of receptive fields        list        Layer, native
-------------------------------  ----------  -------------------
1 map, step 1                    0.34        0.060
1 map, step 1, with a border     0.37        0.070
1 map, step 2, with a border     0.091       0.042
8 maps, step 1                   2.76        0.50
1 map, fields of 9 x 9, step 1   1.10        0.14

Net of the generator             Lists       New layers
-------------------------------  ----------  -------------------
Shared weights                   0.31        0.096
Receptive fields                 0.32        0.12
```

- Measured on an AMD EPYC 9B45 with GCC 11.4 and OpenBLAS 0.3.20
  (OPENBLAS_NUM_THREADS=1). Single runs; layers are the best of 30 passes
  (12 for the receptive fields), epochs the median of 5.
- With a step of 2 the loops gain least (2 times): the compiler does not
  vectorize them as well. Convolution layers have the matrix product for
  that, layers of receptive fields do not.
- Layers with a million weights or more are updated by several threads,
  and the update rules update a whole array of weights in one call
  (UpdateFunction::updateMany). With the 100 000 weights per layer of the
  nets above, threads cost more than they bring.
- GCC 11 does not vectorize at -O2, later versions do: with them the
  difference between -O2 and native is smaller.
- With the reference BLAS the matrix product is as slow as or up to 4 times
  slower than the loops, and the net with 8-16-32-8 maps takes 2.1 s per
  epoch either way.
- PyTorch 2.14 needs 2.4 s for one pass over the same images through the
  same net on that processor (24 threads, its default, batches of 128,
  without the update) and 0.09 s on an RTX PRO 6000.

## Cross-entropy for whole batches

Since December 2026 the MultimodalCrossEntropyOutputLayer takes several
patterns at once: its matrix products are those of a fully connected layer.

- For 128 patterns after 512 units, with OpenBLAS: 0.14 ms instead of 0.40
  ms for 10 outputs, 8.1 ms instead of 32.9 ms for 1000. With the reference
  BLAS nothing changes.
- As the output layer of a net it calculates the error itself, from the net
  inputs: the cross-entropy stays finite where an output rounds to zero.
  Net::train and Net::test report this cross-entropy for such nets, whatever
  error function they were given. They used to report the squared error
  unless MultimodalCrossEntropy was passed.
- Error functions have a method for a whole pattern
  (ErrorFunction::pattern): one call per pattern instead of two per output.
  Own error functions need not implement it.

## Training an autoencoder from the outside in

Since December 2026 the DeepAutoEncoder has a second way to train a deep
autoencoder in stages, beside pretrain: incrementalTrain.

- pretrain trains each pair of layers on the codes of the stage before,
  which stay fixed, and trains the whole net only at the end.
- incrementalTrain puts the next encoder layer and the next decoder layer
  into the middle of the autoencoder trained so far and trains that whole
  autoencoder on the patterns themselves. A stage first warms up its two
  new layers while the others are held, then trains all its layers.
- So every stage reports the error of reconstructing the patterns, and a
  stage that did not work shows at once.
- It uses the net as it is: its update function, its activation functions
  and its weights as starting weights. pretrain always uses RProp and
  draws its own weights.

```cpp
net->setUpdateFunc(NPP_RPROP, params);
net->initWeights(NPP_UNIFORM, 0.1);
DeepAutoEncoder autoEncoder(net, true);
std::vector<StageParams> stages(autoEncoder.getStageCount(), StageParams(50, 150)); // warm-up epochs, epochs of all layers
std::vector<StageResult> reached = autoEncoder.incrementalTrain(*pattern, stages, patternTest);
```

A first check on the slot car images of the demo (500 trained on, 500
not), with a small net of fully connected layers, 4352-256-64-16 units to
a code of 2 or 4 units and back, logistic units and RProp. All three ways
got 3000 epochs; three runs each; measured on the images not trained on.
"Car shown" is the share of the car's difference to the empty track that
a reconstruction shows, "without car" the images that show less than half.

| Code | Way of training | Error in grey levels of 255 | Car shown | Without car, of 500 |
| --- | --- | --- | --- | --- |
| 2 units | all layers from the start | 5.0 to 5.4 | 0.83 to 0.84 | 22 to 25 |
| 2 units | pretrain, then all layers | 4.3 to 4.6 | 0.84 | 6 to 12 |
| 2 units | incrementalTrain | 4.1 to 4.3 | 0.86 to 0.87 | 8 to 12 |
| 4 units | all layers from the start | 3.9 to 4.2 | 0.88 to 0.90 | 7 to 11 |
| 4 units | pretrain, then all layers | 3.2 to 3.4 | 0.91 to 0.92 | 0 |
| 4 units | incrementalTrain | 3.1 to 3.3 | 0.91 to 0.93 | 2 to 3 |

- The stages with codes of 256, 64 and 16 units each end at 3.7 to 4.0
  grey levels and show the car in every image.
- Putting in new layers throws the error back at first, to that of the
  empty track for narrow codes. For the wide codes 200 epochs bring it
  back; the narrowest code needs most of the epochs. With the same 200
  epochs for every stage (800 in total) the last stage was not finished
  and the result was worse than with the two other ways.
- With this old recipe it is level with pretrain and better than training
  all layers from the start.
- With ReLU units, Glorot's weights and Adam (rate 0.001, 10 updates per
  epoch, 1000 epochs, one run) only incrementalTrain learns anything on
  this net: training all layers from the start and pretrain both stay at
  10.7 grey levels, the error of the empty track, and show no car. The
  stages of incrementalTrain with codes of 64 and 16 units reach 3.9 to
  4.5 grey levels and show the car. Its last stage, the code of 2 or 4
  ReLU units, does not: it ends at 9 grey levels, with a third of the car.
  The narrow code is what remains to be solved for this recipe.
  A caution on this comparison: the rate of Adam was not adapted to the
  4352 inputs per unit of the first layer, which are all positive. Such a
  layer can be driven into saturation within the first epoch at this
  rate. That may be why training all layers from the start learned
  nothing; it has not been checked.

A stage can have its own rates, the training can start at a later stage,
and a function can be called after every epoch:

```cpp
stages[3] = StageParams(100, 1900, 1e-4, 1e-5);  // warm-up epochs, epochs, rate of the warm-up, rate of all layers
net->loadNet("saved_after_stage_2.net");         // a checkpoint: saveNet in the function called after a stage
autoEncoder.incrementalTrain(*pattern, stages, patternTest, std::cout, 10, DeepAutoEncoder::StageObserver(),
                             3,                  // start with stage 3, the layers of the stages before are trained
                             [](int stage, int epoch, bool warmup, double mse, Net&) { /* draw a learning curve */ });
```

The rates replace the first parameter of the update function for that
stage: Adam's learning rate or RProp's first step. The demo in
demo_src/live_training uses all three: it trains from the outside in,
saves and loads checkpoints, and draws the learning curves in a web
browser while the training runs.

With these, the last stage of the ReLU/Adam check above was tried again
from a checkpoint: the net saved before its last pair of layers is put
in, where the code of 16 units reaches 4.5 grey levels. One run each,
2000 epochs for the last stage where nothing else is said, the first 100
of them warm-up.

| Code units | Rate in the warm-up | Rate of all layers | Error in grey levels | Car shown | Without car, of 500 |
| --- | --- | --- | --- | --- | --- |
| ReLU, 700 epochs (as above) | 0.001 | 0.001 | 9.0 | 0.30 | 382 |
| ReLU | 0.001 | 0.001 | 7.0 | 0.58 | 149 |
| ReLU | 0.0001 | 0.0001 | 9.0 | 0.30 | 395 |
| ReLU | 0.0001 | 0.00001 | 10.1 | 0.09 | 474 |
| ReLU | 0.00001 | 0.00001 | 10.3 | 0.06 | 485 |
| ReLU | 0.001 | 0.00001 | 10.0 | 0.12 | 480 |
| linear | 0.0001 | 0.0001 | 8.8 | 0.37 | 350 |
| linear | 0.001 | 0.001 | 5.5 | 0.77 | 43 |
| linear, 2000 epochs more at 0.0003 | | | 4.1 | 0.90 | 15 |
| linear, 2000 epochs more at 0.0001 | | | 4.3 | 0.87 | 17 |

- Putting in the last pair of layers throws the error on the images
  trained on to 68 to 70 grey levels (46 with linear code units), far
  above that of the empty track (10.7).
- In the 100 epochs of warm-up the two new layers alone bring it down to
  14 to 63 grey levels, the further the larger the rate. Once all layers
  learn, every run is at the error of the empty track within 25 to 100
  epochs, whatever its rate, and leaves it the faster the larger the rate
  is. So small rates do not help here: they only slow the stage down.
- A longer warm-up does not help: with the outer layers held, the two
  new layers stop improving after about 500 epochs, at 24 grey levels
  (ReLU code units) or 16 (linear ones). 3000 epochs of warm-up followed
  by gentle training of all layers was the worst of all ways tried.
- The outer layers always move away from what they had learned as soon
  as they learn again, at every rate, also in the stages and runs that
  end well: they re-adapt to the pair between them. The demo measures it
  (mse_outer).
- RProp with one update per epoch was slower in this stage than Adam
  with 10: 9.0 against 6.2 grey levels (ReLU code units), 6.9 against 4.9
  (linear ones) after the same 2000 epochs.
- Linear code units instead of ReLU units help most. The ReLU units are
  not dead. In the two ReLU runs that stayed at 9.0 grey levels only one
  of the two units varies much over the images; in the better runs both
  do.
- With linear code units and a rate that is lowered at the end, the
  recipe of ReLU units and Adam reaches what the old recipe reached above
  (4.1 to 4.3 grey levels, 8 to 12 images without car), in 4300 epochs
  of 10 updates instead of 3000 of one.

### pretrain with other units than logistic ones

Until December 2026 pretrain was of no use to an autoencoder of ReLU
units: right after it, the net above reconstructed the slot car images
with an error of 76 grey levels, seven times that of answering every
image with the empty track (10.7), and training all layers afterwards
took 1750 epochs to get back to the empty track.

- The cause: pretrain trains each pair of layers in a small net of its
  own, and that net always had logistic units and first weights from
  -0.5 to 0.5, whatever the autoencoder had. Weights trained for
  logistic units are of no use between ReLU units.
- Now the small nets have the units the two layers have in the
  autoencoder, and for units that are not logistic their first weights
  are drawn with NPP_GLOROT. They are still trained with RProp. An
  autoencoder of logistic units is pretrained exactly as before.
- Each of the two changes alone is not enough (58 and 37 grey levels
  after pretraining); with both the ReLU net starts at the empty track.
  Adam in the small nets instead of RProp was worse (34).

On the 500 images not trained on, one run each; old recipe 748 epochs of
pretraining and 2250 of all layers with RProp, ReLU nets (with a linear
code layer) 748 and 4000 with Adam, 10 updates per epoch, rate 0.001 and
for the second half 0.0003:

| Net | After pretraining | Fully trained | Car shown | Without car, of 500 |
| --- | --- | --- | --- | --- |
| logistic units, code of 2 | 10.5 | 4.8 | 0.84 | 9 |
| ReLU units, code of 2, pretrain as it was | 75.8 | 10.7 | 0.00 | 500 |
| ReLU units, code of 2 | 11.0 | 3.5 | 0.93 | 12 |
| logistic units, code of 4 | 9.7 | 3.3 | 0.92 | 0 |
| ReLU units, code of 4 | 10.4 | 2.3 | 0.98 | 1 |

(Errors in grey levels of 255.)

## Getting it

The latest (development) version of N++2 can be downloaded from GitHub:

```sh
git clone https://github.com/salange/NPP2
```

N++2 comes under the BSD licence. Feel free to use, modify and redistribute.
For more information please contact the original author via Email:
sascha77@googlemail.com

The further development of n++2 will be an ongoing process open to the
public. We're open for any contributions and appreciate any help in improving
the code, build-system and documentation. If interested to participate,
please don't hesitate to contact us!

## Directories

This directory includes the following subdirectories:

```text
src             source code for n++2
doc             documentation (latex and doxygen-generated files)
demo_src        demo source code of applications
examples        network descriptions and pattern sets
npp2.xcodeproj  project file (Xcode 4.0)
```

The following subdirectories will be created during the build procedure:

```text
include         headerfiles to be included from application programs
lib             object files to be linked to application programs
build           build files (Xcode)
bin             executable files
```

## Tested on

N++2 was tested on:

- OS X Lion   (Xcode and cmake)
- Ubuntu 10.04 LTS  (cmake)
- Ubuntu 22.04 LTS  (cmake, modernized version)
- Arch Linux with GCC 16  (cmake, modernized version)

## Building

Create a build-directory for storing configuration and temporary files:

```sh
mkdir build_cmake
```

Change to directory:

```sh
cd build_cmake
```

Configure cmake and create make files (also builds the demos):

```sh
cmake -DDEMOS=ON ..
```

Build and install n++2:

```sh
make
make install
```

## Tests

Running the regression tests (needs GoogleTest; when it is not installed,
cmake fetches it):

```sh
cmake -DTESTS=ON ..
make
ctest
```

Add -DSANITIZE=ON to run them under the address and undefined-behavior
sanitizers, which also report memory that was freed wrongly or never.
Demos and tests link a BLAS library with the C interface: the one named
"cblas" where there is one, otherwise OpenBLAS or the system's BLAS, as on
Ubuntu. cmake prints which one as NPP2_BLAS. To choose it yourself:
-DNPP2_BLAS=<library>.

## Documentation

Create API-documentation from sources:

```sh
make doc
```

The documentation can be found in
doc/api/html/
