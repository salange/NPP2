/* Tests for the convolution layer with channels (ChannelConvolutionLayer), its
 * generator and the activation of whole layers.
 *
 * The layer is checked against three things that do not share its code: sums
 * written out naively in this file, the old ConvolutionLayer with its list of
 * connections, and differences of the error for small changes of a weight.
 */

#include <cmath>
#include <cstdlib>
#include <sstream>
#include <unistd.h>
#include <vector>

#include <gtest/gtest.h>

#include "AdvancedLayerTypes.h"
#include "ChannelConvolutionLayer.h"
#include "DeepAutoEncoder.h"
#include "FullyConnectedLayer.h"
#include "NetGenerator.h"
#include "PatternSet.h"
#include "npp2.h"

using namespace NPP2;

namespace {

typedef ChannelConvolutionLayer::ChannelConvolutionLayerArguments ConvolutionArguments;
typedef FullyConnectedLayer::FullyConnectedLayerArguments FullArguments;

/** One layer under test: its maps, the maps before it and how it is built. */
struct Case {
  int cols, rows, channels;  // maps of the previous layer
  int out, kernel, step;     // maps of the layer, its kernels and their step
  bool transposed, shareBias;
  int product;
  bool fields, border;       // receptive fields instead of shared weights; kernels over the edge of the maps
};

std::ostream& operator<<(std::ostream& out, const Case& c)
{
  return out << c.channels << " maps of " << c.cols << "x" << c.rows << " to " << c.out << ", kernel " << c.kernel << ", step " << c.step
             << (c.transposed ? ", transposed" : "") << (c.shareBias ? "" : ", bias per unit") << (c.product == NPP_MATRIX ? ", matrix" : ", loops")
             << (c.fields ? ", receptive fields" : "") << (c.border ? ", border" : "");
}

FTYPE randomValue(double range = 1.) { return (FTYPE)((2. * drand48() - 1.) * range); }

/** A net of the previous layer and the layer under test, with random weights
 * and linear units, so that outputs are net inputs. */
struct Pair {
  Net net;
  BasicLayerType* previous;
  ChannelConvolutionLayer* layer;
  ChannelConvolutionLayer::Geometry g;

  Pair(const Case& c, int copies = 0, int activation = NPP_LINEAR) : net(copies)
  {
    net.addLayer(new FullArguments(c.cols, c.rows * c.channels), true);
    if (c.transposed) {  // large enough for every place, with a row and a column to spare that only get the bias
      int reach = c.kernel - (c.border ? 2 * (c.kernel / 2) : 0);
      int cols = (c.cols - 1) * c.step + reach + 1, rows = (c.rows - 1) * c.step + reach + 1;
      net.addLayer(new ConvolutionArguments(cols, rows, c.out, c.kernel, c.step, c.channels, true, c.shareBias, c.product, !c.fields, c.border), true);
    }
    else {
      net.addLayer(new ConvolutionArguments(c.out, c.kernel, c.step, c.channels, c.shareBias, c.product, !c.fields, c.border), true);
    }
    previous = net.layers[0];
    layer = static_cast<ChannelConvolutionLayer*>(net.layers[1]);
    layer->connectLayer(previous);
    net.setLayerActivationFunction(1, activation);
    FTYPE params[MAX_PARAMS] = {0.1, 0.5, 0.};
    net.setUpdateFunc(NPP_RPROP, params);
    net.initWeights(NPP_UNIFORM, 0.5);
    g = layer->geometry;
  }

  FTYPE* in(int copy = 0, int row = 0) { return &previous->out[previous->copyPos(copy) + row * (previous->numUnits + 1) + 1]; }
  FTYPE* out(int copy = 0, int row = 0) { return &layer->out[layer->copyPos(copy) + row * (layer->numUnits + 1) + 1]; }
  FTYPE* dEdo(int copy = 0, int row = 0) { return &layer->dEdo[layer->copyPos(copy) + row * (layer->numUnits + 1) + 1]; }
  FTYPE* dedout(int copy = 0) { return &previous->dEdo[previous->copyPos(copy) + 1]; }
  void fillInput(int copy = 0, int row = 0) { for (int i = 0; i < previous->numUnits; i++) in(copy, row)[i] = randomValue(); }

  // the units of both sides by map, row and column
  int wide(int c, int y, int x) const { return (c * g.wideRows + y) * g.wideCols + x; }
  int narrow(int n, int y, int x) const { return (n * g.narrowRows + y) * g.narrowCols + x; }
};

/** What the layer should give, summed up connection by connection. */
struct Expected {
  std::vector<double> netin, dWeights, dedout;

  Expected(Pair& p, const FTYPE* input, const FTYPE* derivative)
  : netin(p.layer->numUnits), dWeights(p.layer->numWeights, 0.), dedout(p.previous->numUnits, 0.)
  {
    const ChannelConvolutionLayer::Geometry& g = p.g;
    const bool transposed = p.layer->transposed;
    for (int i = 0; i < p.layer->numUnits; i++) {
      netin[i] = p.layer->bias(i);
      dWeights[p.layer->shareBias ? i / (p.layer->mapRows * p.layer->numCols) : i] += derivative[i];
    }
    for (int n = 0; n < g.narrowChannels; n++) for (int c = 0; c < g.wideChannels; c++)
      for (int ky = 0; ky < g.kernel; ky++) for (int kx = 0; kx < g.kernel; kx++) {
        const int kernel = ((n * g.wideChannels + c) * g.kernel + ky) * g.kernel + kx;
        for (int y = 0; y < g.narrowRows; y++) for (int x = 0; x < g.narrowCols; x++) {
          const int largeY = y * g.step + ky - g.pad, largeX = x * g.step + kx - g.pad;
          if (largeY < 0 || largeY >= g.wideRows || largeX < 0 || largeX >= g.wideCols) continue;  // beyond the edge
          const double weight = p.layer->kernelWeight(n, c, ky, kx, y, x);
          double& dWeight = dWeights[p.layer->numBiases + (p.layer->shareWeights ? kernel : kernel * g.places() + y * g.narrowCols + x)];
          int small = p.narrow(n, y, x), large = p.wide(c, largeY, largeX);
          if (!transposed) {  // from the large maps of the previous layer to the small ones of the layer
            netin[small] += weight * input[large];
            dWeight += derivative[small] * input[large];
            dedout[large] += weight * derivative[small];
          }
          else {              // from the small maps of the previous layer to the large ones of the layer
            netin[large] += weight * input[small];
            dWeight += derivative[large] * input[small];
            dedout[small] += weight * derivative[large];
          }
        }
      }
  }
};

void expectNear(const std::vector<double>& expected, const FTYPE* actual, const char* what)
{
  for (size_t i = 0; i < expected.size(); i++) {
    ASSERT_NEAR(expected[i], actual[i], 1e-4 * (1. + std::fabs(expected[i]))) << what << " " << i;
  }
}

const Case cases[] = {
  {9, 7, 1, 1, 3, 1, false, true, NPP_LOOPS},
  {9, 7, 1, 1, 3, 1, false, true, NPP_MATRIX},
  {12, 10, 3, 4, 5, 1, false, true, NPP_LOOPS},
  {12, 10, 3, 4, 5, 1, false, true, NPP_MATRIX},
  {13, 11, 2, 3, 3, 2, false, true, NPP_LOOPS},    // a step of 2
  {13, 11, 2, 3, 3, 2, false, true, NPP_MATRIX},
  {14, 11, 2, 3, 3, 2, false, false, NPP_LOOPS},   // a column the kernels do not reach, a bias per unit
  {14, 11, 2, 3, 3, 2, false, false, NPP_MATRIX},
  {8, 6, 4, 2, 1, 1, false, true, NPP_LOOPS},      // kernels of size 1: only mix the maps
  {8, 6, 4, 2, 1, 1, false, true, NPP_MATRIX},
  {8, 6, 4, 2, 1, 2, false, true, NPP_LOOPS},
  {20, 5, 1, 2, 5, 3, false, true, NPP_LOOPS},     // more than 8 columns in a row of the gradient
  {5, 4, 3, 2, 3, 1, true, true, NPP_LOOPS},       // transposed, for decoders
  {5, 4, 3, 2, 3, 1, true, true, NPP_MATRIX},
  {5, 4, 3, 2, 3, 2, true, false, NPP_LOOPS},
  {5, 4, 3, 2, 3, 2, true, false, NPP_MATRIX},
  {6, 5, 2, 1, 1, 2, true, true, NPP_LOOPS},
  // receptive fields: weights of their own at every place
  {9, 7, 1, 1, 3, 1, false, true, NPP_LOOPS, true},
  {12, 10, 3, 4, 5, 1, false, true, NPP_LOOPS, true},
  {13, 11, 2, 3, 3, 2, false, false, NPP_LOOPS, true},
  {14, 11, 2, 3, 3, 2, false, true, NPP_MATRIX, true},  // asked for a matrix product: there is none, loops it is
  {8, 6, 4, 2, 1, 1, false, true, NPP_LOOPS, true},
  {5, 4, 3, 2, 3, 1, true, true, NPP_LOOPS, true},
  {5, 4, 3, 2, 3, 2, true, false, NPP_LOOPS, true},
  // a border: kernels reach over the edge by half their size
  {9, 7, 1, 1, 3, 1, false, true, NPP_LOOPS, false, true},
  {9, 7, 1, 1, 3, 1, false, true, NPP_MATRIX, false, true},
  {12, 10, 3, 4, 5, 1, false, true, NPP_LOOPS, false, true},
  {12, 10, 3, 4, 5, 1, false, true, NPP_MATRIX, false, true},
  {13, 11, 2, 3, 5, 2, false, false, NPP_LOOPS, false, true},
  {13, 11, 2, 3, 5, 2, false, false, NPP_MATRIX, false, true},
  {12, 10, 2, 3, 3, 2, false, true, NPP_LOOPS, false, true},
  {3, 2, 1, 2, 5, 1, false, true, NPP_LOOPS, false, true},   // the kernel is larger than the map
  {5, 4, 3, 2, 3, 1, true, true, NPP_LOOPS, false, true},
  {5, 4, 3, 2, 3, 1, true, true, NPP_MATRIX, false, true},
  {5, 4, 3, 2, 5, 2, true, false, NPP_LOOPS, false, true},
  {5, 4, 3, 2, 5, 2, true, false, NPP_MATRIX, false, true},
  // both
  {12, 10, 3, 4, 5, 1, false, true, NPP_LOOPS, true, true},
  {13, 11, 2, 3, 5, 2, false, false, NPP_LOOPS, true, true},
  {5, 4, 3, 2, 3, 2, true, true, NPP_LOOPS, true, true},
};

class ChannelConvolution : public testing::TestWithParam<Case> {};

}  // namespace


TEST_P(ChannelConvolution, MatchesTheSumsOverAllConnections)
{
  srand48(7);
  Pair p(GetParam());
  p.fillInput();
  std::vector<FTYPE> input(p.in(), p.in() + p.previous->numUnits), derivative(p.layer->numUnits);
  for (size_t i = 0; i < derivative.size(); i++) derivative[i] = randomValue();
  Expected expected(p, &input[0], &derivative[0]);

  p.layer->forwardPass(&p.previous->out[0], 0, 1);
  expectNear(expected.netin, p.out(), "net input");

  for (size_t i = 0; i < derivative.size(); i++) p.dEdo()[i] = derivative[i];
  for (int i = 0; i < p.previous->numUnits; i++) p.dedout()[i] = 99.;  // must be overwritten, not added to
  p.layer->backwardPass(p.dedout(), 0, 1);
  expectNear(expected.dWeights, &p.layer->dEdw[0], "derivative for weight");
  expectNear(expected.dedout, p.dedout(), "derivative for the previous layer's unit");
  for (int i = 0; i < p.layer->numUnits; i++) ASSERT_EQ(0., p.dEdo()[i]) << "dEdo is cleared";
}

TEST_P(ChannelConvolution, SeveralPatternsAtOnceAndCopiesGiveTheSame)
{
  srand48(11);
  const int rows = 3, copy = 2;
  Pair single(GetParam()), batch(GetParam(), copy);
  batch.layer->weights = single.layer->weights;
  std::vector<double> dWeights(single.layer->numWeights, 0.);
  std::vector<std::vector<FTYPE> > outputs, dedouts;
  for (int r = 0; r < rows; r++) {  // one after the other in the first net
    single.fillInput();
    for (int i = 0; i < batch.previous->numUnits; i++) batch.in(copy, r)[i] = single.in()[i];
    single.layer->forwardPass(&single.previous->out[0], 0, 1);
    outputs.push_back(std::vector<FTYPE>(single.out(), single.out() + single.layer->numUnits));
    for (int i = 0; i < single.layer->numUnits; i++) single.dEdo()[i] = batch.dEdo(copy, r)[i] = randomValue();
    single.layer->backwardPass(single.dedout(), 0, 1);
    dedouts.push_back(std::vector<FTYPE>(single.dedout(), single.dedout() + single.previous->numUnits));
  }
  for (int i = 0; i < single.layer->numWeights; i++) dWeights[i] = single.layer->dEdw[i];

  batch.layer->forwardPass(&batch.previous->out[batch.previous->copyPos(copy)], copy, rows);
  batch.layer->backwardPass(batch.dedout(copy), copy, rows);
  for (int r = 0; r < rows; r++) {
    for (int i = 0; i < batch.layer->numUnits; i++) ASSERT_NEAR(outputs[r][i], batch.out(copy, r)[i], 1e-5) << "output " << i << " of pattern " << r;
    const FTYPE* dedout = batch.dedout(copy) + r * (batch.previous->numUnits + 1);
    for (int i = 0; i < batch.previous->numUnits; i++) ASSERT_NEAR(dedouts[r][i], dedout[i], 1e-4) << "dedout " << i << " of pattern " << r;
  }
  expectNear(dWeights, &batch.layer->dEdw[(size_t)batch.layer->numWeights * copy], "derivative for weight");
  for (int i = 0; i < batch.layer->numWeights; i++) ASSERT_EQ(0., batch.layer->dEdw[i]) << "the first copy stays untouched";
}

TEST_P(ChannelConvolution, DerivativesMatchDifferencesOfTheError)
{
  srand48(13);
  Pair p(GetParam(), 0, NPP_LOGISTIC);
  p.fillInput();
  std::vector<FTYPE> input(p.in(), p.in() + p.previous->numUnits), target(p.layer->numUnits), output(p.layer->numUnits);
  for (size_t i = 0; i < target.size(); i++) target[i] = (FTYPE)drand48();

  p.net.forwardPass(&input[0], &output[0]);
  for (size_t i = 0; i < output.size(); i++) output[i] -= target[i];  // dE/do of half the squared error
  std::vector<FTYPE> dedin(input.size());
  p.net.backwardPass(&output[0], &dedin[0]);

  struct { double operator()(Pair& p, const std::vector<FTYPE>& input, const std::vector<FTYPE>& target) {
    std::vector<FTYPE> output(target.size());
    p.net.forwardPass(&input[0], &output[0]);
    double error = 0.;
    for (size_t i = 0; i < output.size(); i++) error += .5 * ((double)output[i] - target[i]) * ((double)output[i] - target[i]);
    return error;
  } } error;
  const double step = sizeof(FTYPE) == 8 ? 1e-5 : 1e-2, tolerance = sizeof(FTYPE) == 8 ? 1e-6 : 3e-2;
  for (int i = 0; i < p.layer->numWeights; i += 1 + p.layer->numWeights / 23) {  // a sample of the weights
    const FTYPE weight = p.layer->weights[i];
    p.layer->weights[i] = weight + step;
    double above = error(p, input, target);
    p.layer->weights[i] = weight - step;
    double below = error(p, input, target);
    p.layer->weights[i] = weight;
    double expected = (above - below) / (2 * step);
    EXPECT_NEAR(expected, p.layer->dEdw[i], tolerance * (1. + std::fabs(expected))) << "weight " << i;
  }
  for (size_t i = 0; i < input.size(); i += 1 + input.size() / 17) {              // and of the inputs
    const FTYPE value = input[i];
    input[i] = value + step;
    double above = error(p, input, target);
    input[i] = value - step;
    double below = error(p, input, target);
    input[i] = value;
    double expected = (above - below) / (2 * step);
    EXPECT_NEAR(expected, dedin[i], tolerance * (1. + std::fabs(expected))) << "input " << i;
  }
}

INSTANTIATE_TEST_SUITE_P(Layers, ChannelConvolution, testing::ValuesIn(cases));


// The old ConvolutionLayer walks a list of connections. For one map and one
// kernel it is the same layer: with the same weights both must agree.

TEST(ChannelConvolutionAndTheList, AgreeForOneMap)
{
  for (int step = 1; step <= 2; step++) {
    srand48(17 + step);
    const int cols = 21, rows = 13, kernel = 5;
    Net list, loops;
    list.addLayer(new FullArguments(cols, rows), true);
    list.addLayer(new ConvolutionLayer::ConvolutionLayerArguments(1, kernel, step, true, false, false, true, false), true);  // shared weights, no border, one bias
    list.layers[1]->connectLayer(list.layers[0]);
    loops.addLayer(new FullArguments(cols, rows), true);
    loops.addLayer(new ConvolutionArguments(1, kernel, step, 1, true, NPP_LOOPS), true);
    loops.layers[1]->connectLayer(loops.layers[0]);
    ConvolutionLayer* old = static_cast<ConvolutionLayer*>(list.layers[1]);
    ChannelConvolutionLayer* fresh = static_cast<ChannelConvolutionLayer*>(loops.layers[1]);
    ASSERT_EQ(old->numUnits, fresh->numUnits);
    ASSERT_EQ(old->numCols, fresh->numCols);
    ASSERT_EQ(old->weights.size(), fresh->weights.size());  // the bias, then the kernel row by row: the same order
    for (size_t i = 0; i < old->weights.size(); i++) old->weights[i] = fresh->weights[i] = randomValue(0.5);

    std::vector<FTYPE> input(cols * rows), a(old->numUnits), b(old->numUnits), derivative(old->numUnits), dedinA(input.size()), dedinB(input.size());
    for (size_t i = 0; i < input.size(); i++) input[i] = (FTYPE)drand48();
    list.forwardPass(&input[0], &a[0]);
    loops.forwardPass(&input[0], &b[0]);
    for (size_t i = 0; i < a.size(); i++) ASSERT_NEAR(a[i], b[i], 1e-5) << "output " << i << ", step " << step;
    for (size_t i = 0; i < derivative.size(); i++) derivative[i] = randomValue();
    list.backwardPass(&derivative[0], &dedinA[0]);
    loops.backwardPass(&derivative[0], &dedinB[0]);
    for (size_t i = 0; i < old->weights.size(); i++) ASSERT_NEAR(old->dEdw[i], fresh->dEdw[i], 1e-4 * (1. + std::fabs(old->dEdw[i]))) << "weight " << i << ", step " << step;
    for (size_t i = 0; i < input.size(); i++) ASSERT_NEAR(dedinA[i], dedinB[i], 1e-5) << "input " << i << ", step " << step;
  }
}


TEST(ChannelConvolutionSizes, FollowFromKernelAndStep)
{
  Net net;
  net.addLayer(new FullArguments(80, 60 * 3), true);                       // three maps of 80 x 60
  net.addLayer(new ConvolutionArguments(8, 5, 1, 3), true);                // (80 - 5) / 1 + 1 = 76
  EXPECT_EQ(76, net.layers[1]->numCols);
  EXPECT_EQ(56 * 8, net.layers[1]->numRows);
  net.layers[1]->connectLayer(net.layers[0]);
  EXPECT_EQ(8 + 8 * 3 * 25, net.layers[1]->numWeights);                    // a bias per map and a kernel for every pair of maps
  net.addLayer(new ConvolutionArguments(16, 3, 2, 8), true);               // (76 - 3) / 2 + 1 = 37: a step of 2 halves the maps
  EXPECT_EQ(37, net.layers[2]->numCols);
  EXPECT_EQ(27 * 16, net.layers[2]->numRows);
  net.layers[2]->connectLayer(net.layers[1]);
  net.addLayer(new ConvolutionArguments(4, 1, 1, 16), true);               // kernels of size 1: 16 maps become 4 of the same size
  EXPECT_EQ(37, net.layers[3]->numCols);
  EXPECT_EQ(27 * 4, net.layers[3]->numRows);
  net.layers[3]->connectLayer(net.layers[2]);
  EXPECT_EQ(4 + 4 * 16, net.layers[3]->numWeights);
}


TEST(ChannelConvolutionFile, SavedNetLoadsAndGivesTheSameOutputs)
{
  srand48(23);
  ChannelConvolutionNetGenerator generator(12, 9, 2, 0);
  generator.addConvolution(3, 3, 1);
  generator.addConvolution(2, 3, 2);
  generator.addHidden(10);
  generator.shareBias = false;
  Net* net = generator.generateNet(4);
  FTYPE params[MAX_PARAMS] = {0.05, 0.5, 0.};
  net->setUpdateFunc(NPP_RPROP, params);
  std::stringstream file;
  file.precision(9);
  net->saveNet(file);
  Net loaded;
  loaded.loadNet(file);
  ASSERT_EQ(net->layers.size(), loaded.layers.size());
  std::vector<FTYPE> input(12 * 9 * 2), a(input.size()), b(input.size());
  for (size_t i = 0; i < input.size(); i++) input[i] = (FTYPE)drand48();
  net->forwardPass(&input[0], &a[0]);
  loaded.forwardPass(&input[0], &b[0]);
  for (size_t i = 0; i < a.size(); i++) ASSERT_NEAR(a[i], b[i], 1e-5) << "output " << i;
  delete net;
}


namespace {

/** Patterns for an autoencoder: a bright bar at a random place of each of two maps. */
void fillBars(PatternSet& patterns, int count, int cols, int rows, int channels)
{
  int units = cols * rows * channels;
  patterns.pattern_count = count;
  patterns.input_count = units;
  patterns.target_count = 1;
  patterns.name = new char*[count];
  patterns.input = new FTYPE*[count];
  patterns.target = new FTYPE*[count];
  for (int i = 0; i < count; i++) {
    patterns.name[i] = 0;
    patterns.input[i] = new FTYPE[units];
    patterns.target[i] = new FTYPE[1];
    patterns.target[i][0] = 0;
    for (int j = 0; j < units; j++) patterns.input[i][j] = 0.1;
    for (int c = 0; c < channels; c++) {
      int column = lrand48() % cols;
      for (int y = 0; y < rows; y++) patterns.input[i][(c * rows + y) * cols + column] = 0.9;
    }
  }
}

}  // namespace

TEST(ChannelConvolutionNets, DecoderMirrorsTheEncoder)
{
  ChannelConvolutionNetGenerator generator(20, 15, 3, 0);
  generator.addConvolution(6, 5, 1);
  generator.addConvolution(8, 3, 2);
  generator.addConvolution(4, 1, 1);
  generator.addHidden(32);
  Net* net = generator.generateNet(5);
  const int n = net->layers.size();
  // input, 3 convolutions, hidden, code, hidden, the last maps again, 3 transposed layers
  ASSERT_EQ(11, n);
  EXPECT_EQ(5, net->layers[5]->numUnits);
  for (int i = 0; i <= 3; i++) {
    EXPECT_EQ(net->layers[i]->numCols, net->layers[n-1-i]->numCols) << "layer " << i;
    EXPECT_EQ(net->layers[i]->numRows, net->layers[n-1-i]->numRows) << "layer " << i;
  }
  EXPECT_EQ(20 * 15 * 3, net->getTopologyData().outCount);
  EXPECT_TRUE(static_cast<ChannelConvolutionLayer*>(net->layers[n-1])->transposed);
  EXPECT_FALSE(static_cast<ChannelConvolutionLayer*>(net->layers[1])->transposed);
  delete net;
}

TEST(ChannelConvolutionNets, AutoencoderLearnsWithThreadsAndBatches)
{
  for (int product = NPP_LOOPS; product <= NPP_MATRIX; product++) {
    srand48(29);
    const int cols = 12, rows = 8, channels = 2, threads = 3;
    PatternSet patterns;
    fillBars(patterns, 60, cols, rows, channels);
    ChannelConvolutionNetGenerator generator(cols, rows, channels, threads);
    generator.addConvolution(4, 3, 1);
    generator.addConvolution(4, 3, 2);
    generator.product = product;
    Net* net = generator.generateNet(8);
    FTYPE params[MAX_PARAMS] = {0.001, 0.05, 0.};
    net->setUpdateFunc(NPP_RPROP, params);
    double first = net->train(&patterns, threads, true), last = first;
    for (int epoch = 1; epoch < 60; epoch++) last = net->train(&patterns, threads, true);
    EXPECT_GT(first, 0.);
    EXPECT_LT(last, 0.5 * first) << "the error did not halve in 60 epochs, product " << product;
    Error tested = net->test(&patterns, threads, true);
    EXPECT_LT(tested.regrError, 0.5 * first);
    delete net;
  }
}

TEST(ChannelConvolutionNets, CanBePretrainedLayerByLayer)
{
  srand48(31);
  ASSERT_EQ(0, chdir(testing::TempDir().c_str()));  // pretraining writes its nets into the working directory
  const int cols = 10, rows = 8;
  PatternSet patterns;
  fillBars(patterns, 30, cols, rows, 1);
  ChannelConvolutionNetGenerator generator(cols, rows, 1, 2);
  generator.addConvolution(3, 3, 1);
  generator.addConvolution(2, 3, 2);
  Net* net = generator.generateNet(6);
  FTYPE params[MAX_PARAMS] = {0.001, 0.05, 0.};
  net->setUpdateFunc(NPP_RPROP, params);
  DeepAutoEncoder autoencoder(net, true);
  std::vector<CascadeParams> cascades(4, CascadeParams(0.05, 5));
  testing::internal::CaptureStdout();
  autoencoder.pretrain(patterns, cascades);
  std::ostringstream log;
  double error = autoencoder.train(patterns, 3, log);
  testing::internal::GetCapturedStdout();
  EXPECT_TRUE(std::isfinite(error));
  EXPECT_GT(error, 0.);
}


// BasicLayerType::activate and derive treat a whole layer in one loop. They
// must give exactly what the functions give that act_f and deriv_f point to.

TEST(LayerActivation, EqualsTheFunctionsPerUnit)
{
  const int kinds[3] = {NPP_LOGISTIC, NPP_LINEAR, NPP_RELU};
  for (int k = 0; k < 3; k++) {
    srand48(37);
    int topology[2] = {3, 50};
    Net net;
    net.createLayers(2, topology, 0);
    net.connectLayers();
    net.setLayerActivationFunction(1, kinds[k]);
    BasicLayerType* layer = net.layers[1];
    std::vector<FTYPE> netin(50), out(50), dEdo(50), dEdnet(50), cleared(50);
    for (int i = 0; i < 50; i++) { netin[i] = randomValue(20.); dEdo[i] = cleared[i] = randomValue(); }
    netin[0] = 0;
    layer->activate(&netin[0], &out[0], 50);
    layer->derive(&cleared[0], &out[0], &netin[0], &dEdnet[0], 50);
    for (int i = 0; i < 50; i++) {
      ASSERT_EQ(layer->act_f(netin[i]), out[i]) << "kind " << kinds[k] << ", unit " << i;
      ASSERT_EQ(dEdo[i] * layer->deriv_f(out[i], netin[i]), dEdnet[i]) << "kind " << kinds[k] << ", unit " << i;
      ASSERT_EQ(0., cleared[i]);
    }
  }
}
