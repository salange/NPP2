/* The ChannelConvolutionLayer against the layers it stands in for: the
 * ConvolutionLayer and the InvertedLayer with their lists of connections.
 * Nets saved by the original n++2 must still load and answer as they did.
 * And: the update of many weights at once, in one thread or several.
 */

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "AdvancedLayerTypes.h"
#include "ChannelConvolutionLayer.h"
#include "FullyConnectedLayer.h"
#include "NetGenerator.h"
#include "PatternSet.h"
#include "npp2.h"

using namespace NPP2;

namespace {

typedef ChannelConvolutionLayer::ChannelConvolutionLayerArguments Maps;
typedef ConvolutionLayer::ConvolutionLayerArguments List;
typedef FullyConnectedLayer::FullyConnectedLayerArguments Full;

/** Gives a ChannelConvolutionLayer the weights of a layer with a list of the
 * same connections, connection by connection: every connection of the list
 * says which units it joins, and from them follows the place in the kernel.
 * Returns for every weight of the list the weight of the new layer. */
std::vector<int> copyWeights(const IndividuallyConnectedLayer* list, ChannelConvolutionLayer* fresh)
{
  const ChannelConvolutionLayer::Geometry& g = fresh->geometry;
  std::vector<int> place(list->weights.size(), -1);
  for (size_t i = 0; i < list->connections.size(); i++) {
    const IndividuallyConnectedLayer::Connection& c = list->connections[i];
    FTYPE* weight;
    if (c.from == 0) {  // from the bias unit
      weight = &fresh->bias(c.to - 1);
    }
    else {              // from a unit of the previous layer to one of this layer: one of them on the wide side
      int wide = (fresh->transposed ? c.to : c.from) - 1, narrow = (fresh->transposed ? c.from : c.to) - 1;
      int wideX = wide % g.wideCols, wideY = wide / g.wideCols, x = narrow % g.narrowCols, y = narrow / g.narrowCols;
      weight = &fresh->kernelWeight(0, 0, wideY - y * g.step + g.pad, wideX - x * g.step + g.pad, y, x);
    }
    *weight = list->weights[c.index];
    place[c.index] = weight - &fresh->weights[0];
  }
  return place;
}

/** Fills the input with random values, propagates forward and a random
 * derivative backward, and expects both nets to give the same. */
void expectSame(Net& list, Net& fresh, const char* what)
{
  const int inputs = list.getTopologyData().inCount, outputs = list.getTopologyData().outCount;
  ASSERT_EQ(inputs, fresh.getTopologyData().inCount) << what;
  ASSERT_EQ(outputs, fresh.getTopologyData().outCount) << what;
  std::vector<FTYPE> input(inputs), a(outputs), b(outputs), derivative(outputs), dedinA(inputs), dedinB(inputs);
  for (int i = 0; i < inputs; i++) input[i] = (FTYPE)drand48();
  list.forwardPass(&input[0], &a[0]);
  fresh.forwardPass(&input[0], &b[0]);
  for (int i = 0; i < outputs; i++) ASSERT_NEAR(a[i], b[i], 1e-5) << what << ": output " << i;
  for (int i = 0; i < outputs; i++) derivative[i] = (FTYPE)(2. * drand48() - 1.);
  list.backwardPass(&derivative[0], &dedinA[0]);
  fresh.backwardPass(&derivative[0], &dedinB[0]);
  for (int i = 0; i < inputs; i++) ASSERT_NEAR(dedinA[i], dedinB[i], 1e-5) << what << ": derivative for input " << i;
}

void expectSameWeightDerivatives(const IndividuallyConnectedLayer* list, const ChannelConvolutionLayer* fresh, const std::vector<int>& place, const char* what)
{
  for (size_t i = 0; i < place.size(); i++) {
    if (place[i] < 0) continue;  // a weight of the list that no connection uses
    ASSERT_NEAR(list->dEdw[i], fresh->dEdw[place[i]], 1e-4 * (1. + std::fabs(list->dEdw[i]))) << what << ": weight " << i;
  }
}

struct Setting { int cols, rows, kernel, step; bool shareWeights, border, shareBias; };

std::string name(const Setting& s)
{
  std::ostringstream out;
  out << s.cols << "x" << s.rows << ", kernel " << s.kernel << ", step " << s.step << (s.shareWeights ? "" : ", receptive fields")
      << (s.border ? ", over the boundary" : "") << (s.shareBias ? "" : ", bias per unit");
  return out.str();
}

// sizes that the steps divide: there both layers place the same kernels
const Setting settings[] = {
  {21, 13, 5, 1, true, false, true},   {21, 13, 5, 2, true, false, true},   {21, 13, 5, 2, true, false, false},
  {20, 12, 5, 1, true, true, true},    {20, 12, 5, 2, true, true, true},    {20, 12, 3, 2, true, true, false},
  {21, 13, 5, 1, false, false, true},  {21, 13, 5, 2, false, false, false}, {20, 12, 5, 1, false, true, true},
  {20, 12, 3, 2, false, true, false},
};

}  // namespace


TEST(OldAndNewLayers, ConvolutionLayerAndChannelConvolutionLayerAgree)
{
  for (const Setting& s : settings) {
    srand48(71);
    Net list, fresh;
    list.addLayer(new Full(s.cols, s.rows), true);
    list.addLayer(new List(1, s.kernel, s.step, s.shareWeights, s.border, false, s.shareBias, false), true);
    list.layers[1]->connectLayer(list.layers[0]);
    fresh.addLayer(new Full(s.cols, s.rows), true);
    fresh.addLayer(new Maps(1, s.kernel, s.step, 1, s.shareBias, NPP_LOOPS, s.shareWeights, s.border), true);
    fresh.layers[1]->connectLayer(fresh.layers[0]);
    IndividuallyConnectedLayer* old = static_cast<IndividuallyConnectedLayer*>(list.layers[1]);
    ChannelConvolutionLayer* layer = static_cast<ChannelConvolutionLayer*>(fresh.layers[1]);
    ASSERT_EQ(old->numCols, layer->numCols) << name(s);
    ASSERT_EQ(old->numRows, layer->numRows) << name(s);
    for (size_t i = 0; i < old->weights.size(); i++) old->weights[i] = (FTYPE)(drand48() - .5);
    std::vector<int> place = copyWeights(old, layer);
    expectSame(list, fresh, name(s).c_str());
    expectSameWeightDerivatives(old, layer, place, name(s).c_str());
  }
}

TEST(OldAndNewLayers, InvertedLayerAndTransposedLayerAgree)
{
  for (const Setting& s : settings) {
    srand48(73);
    Net list, fresh;
    list.addLayer(new Full(s.cols, s.rows), true);
    list.addLayer(new List(1, s.kernel, s.step, s.shareWeights, s.border, false, s.shareBias, false), true);
    list.layers[1]->connectLayer(list.layers[0]);
    list.addLayer(new InvertedLayer::InvertedLayerArguments(s.cols, s.rows), true);
    static_cast<InvertedLayer*>(list.layers[2])->createInvertedWeights(static_cast<IndividuallyConnectedLayer*>(list.layers[1]));
    list.layers[2]->connectLayer(list.layers[1]);
    fresh.addLayer(new Full(s.cols, s.rows), true);
    fresh.addLayer(new Maps(1, s.kernel, s.step, 1, s.shareBias, NPP_LOOPS, s.shareWeights, s.border), true);
    fresh.layers[1]->connectLayer(fresh.layers[0]);
    fresh.addLayer(new Maps(s.cols, s.rows, 1, s.kernel, s.step, 1, true, false, NPP_LOOPS, s.shareWeights, s.border), true);  // the inverted layer has a bias per unit
    fresh.layers[2]->connectLayer(fresh.layers[1]);
    std::vector<int> places[3];
    for (int i = 1; i <= 2; i++) {
      IndividuallyConnectedLayer* old = static_cast<IndividuallyConnectedLayer*>(list.layers[i]);
      for (size_t w = 0; w < old->weights.size(); w++) old->weights[w] = (FTYPE)(drand48() - .5);
      places[i] = copyWeights(old, static_cast<ChannelConvolutionLayer*>(fresh.layers[i]));
    }
    expectSame(list, fresh, name(s).c_str());
    for (int i = 1; i <= 2; i++) {
      expectSameWeightDerivatives(static_cast<IndividuallyConnectedLayer*>(list.layers[i]), static_cast<ChannelConvolutionLayer*>(fresh.layers[i]), places[i], name(s).c_str());
    }
  }
}


// The generator builds the new layers now, and the old ones with a switch.

TEST(OldAndNewGenerator, BuildTheSameNetOfDifferentLayers)
{
  const Setting generated[] = { {21, 13, 5, 2, true, false, false}, {20, 12, 5, 2, true, true, false}, {20, 12, 3, 2, false, true, false} };
  for (const Setting& s : generated) {
    srand48(79);
    ConvolutionNetGenerator generator(s.cols, s.rows, 0, s.kernel, s.shareWeights, 1, 2., s.shareBias, s.border, 2);
    Net* fresh = generator.generateNet(5, 0);
    generator.useListLayers = true;
    freopen("/dev/null", "w", stderr);  // the old layers report how they connect
    Net* list = generator.generateNet(5, 0);
    ASSERT_EQ(list->layers.size(), fresh->layers.size()) << name(s);
    const int n = list->layers.size();
    for (int i = 1; i < n; i++) {
      ASSERT_EQ(list->layers[i]->numUnits, fresh->layers[i]->numUnits) << name(s) << ", layer " << i;
      bool sparse = i <= 2 || i >= n - 2;
      EXPECT_EQ(sparse ? "IndividuallyConnectedLayer" : "FullyConnectedLayer", list->layers[i]->identifer);
      EXPECT_EQ(sparse ? "ChannelConvolutionLayer" : "FullyConnectedLayer", fresh->layers[i]->identifer);
      if (sparse) {
        copyWeights(static_cast<IndividuallyConnectedLayer*>(list->layers[i]), static_cast<ChannelConvolutionLayer*>(fresh->layers[i]));
      }
      else {
        fresh->layers[i]->copyWeights(list->layers[i]);
      }
    }
    expectSame(*list, *fresh, name(s).c_str());
    delete list;
    delete fresh;
  }
}

TEST(OldAndNewGenerator, SeveralKernelsBecomeMaps)
{
  ConvolutionNetGenerator generator(20, 12, 0, 3, true, 4, 2., false, true, 2);
  Net* net = generator.generateNet(5, 0);
  ChannelConvolutionLayer *first = static_cast<ChannelConvolutionLayer*>(net->layers[1]), *second = static_cast<ChannelConvolutionLayer*>(net->layers[2]);
  EXPECT_EQ(4, first->channels);
  EXPECT_EQ(20, first->numCols);        // over the boundary with a step of 1: the size of the input
  EXPECT_EQ(12 * 4, first->numRows);
  EXPECT_EQ(4, second->inputChannels);  // the second layer's kernels span the four maps
  EXPECT_EQ(4, second->channels);
  EXPECT_EQ(10, second->numCols);
  EXPECT_EQ(6 * 4, second->numRows);
  EXPECT_EQ(20 * 12, net->getTopologyData().outCount);
  delete net;
}


// Nets saved by the original n++2 (the tag original-modern-compiler-version,
// 64 bit) with what they answered there to a fixed input. They hold their
// sparse layers as lists of connections and must keep loading and answering.

namespace {

void expectOriginalAnswers(const std::string& name)
{
  Net net;
  net.loadNet(std::string(NPP2_TEST_DATA) + "/" + name + ".net");
  const int inputs = net.getTopologyData().inCount;
  ASSERT_EQ(inputs, net.getTopologyData().outCount);
  std::vector<FTYPE> input(inputs), output(inputs);
  for (int i = 0; i < inputs; i++) input[i] = (FTYPE)std::fmod(i * 0.37, 1.0);
  net.forwardPass(&input[0], &output[0]);
  std::ifstream expected((std::string(NPP2_TEST_DATA) + "/" + name + ".expected").c_str());
  for (int i = 0; i < inputs; i++) {
    double value;
    ASSERT_TRUE(expected >> value) << name << ": answer " << i << " is missing";
    ASSERT_NEAR(value, output[i], 1e-5) << name << ": output " << i;
  }
  // and it still trains: one epoch on the pattern it just answered
  PatternSet patterns;
  patterns.pattern_count = 1;
  patterns.input_count = inputs;
  patterns.target_count = 1;
  patterns.name = new char*[1];
  patterns.input = new FTYPE*[1];
  patterns.target = new FTYPE*[1];
  patterns.name[0] = 0;
  patterns.input[0] = new FTYPE[inputs];
  patterns.target[0] = new FTYPE[1];
  for (int i = 0; i < inputs; i++) patterns.input[0][i] = input[i];
  double first = net.train(&patterns, 1, true), second = net.train(&patterns, 1, true);
  EXPECT_TRUE(std::isfinite(first));
  EXPECT_LT(second, first);
}

}  // namespace

TEST(NetsOfTheOriginalVersion, ConvolutionStillLoadsAndAnswers)
{
  expectOriginalAnswers("original_convolution");
}

TEST(NetsOfTheOriginalVersion, ReceptiveFieldsWithTwoKernelsStillLoadAndAnswer)
{
  expectOriginalAnswers("original_receptive_fields");
}


// A net with the new layers: receptive fields and a border are kept in the
// file, and files written before the layer had them still load.

TEST(ChannelConvolutionFile, KeepsReceptiveFieldsAndBorder)
{
  srand48(83);
  ChannelConvolutionNetGenerator generator(10, 8, 2, 0);
  generator.addConvolution(3, 3, 1);
  generator.addConvolution(2, 3, 2);
  generator.shareWeights = false;
  generator.border = true;
  Net* net = generator.generateNet(4);
  FTYPE params[MAX_PARAMS] = {0.05, 0.5, 0.};
  net->setUpdateFunc(NPP_RPROP, params);
  std::stringstream file;
  file.precision(9);
  net->saveNet(file);
  Net loaded;
  loaded.loadNet(file);
  ChannelConvolutionLayer* layer = static_cast<ChannelConvolutionLayer*>(loaded.layers[1]);
  EXPECT_FALSE(layer->shareWeights);
  EXPECT_TRUE(layer->border);
  EXPECT_EQ(10, layer->numCols);  // with the border a step of 1 keeps the size
  std::vector<FTYPE> input(10 * 8 * 2), a(input.size()), b(input.size());
  for (size_t i = 0; i < input.size(); i++) input[i] = (FTYPE)drand48();
  net->forwardPass(&input[0], &a[0]);
  loaded.forwardPass(&input[0], &b[0]);
  for (size_t i = 0; i < a.size(); i++) ASSERT_NEAR(a[i], b[i], 1e-5) << "output " << i;
  delete net;
}

TEST(ChannelConvolutionFile, LoadsFilesWithoutTheTwoNewNumbers)
{
  srand48(89);
  Net net;
  net.addLayer(new Full(9, 7 * 2), true);
  net.addLayer(new Maps(3, 3, 2, 2, true, NPP_LOOPS), true);
  net.layers[1]->connectLayer(net.layers[0]);
  FTYPE params[MAX_PARAMS] = {0.05, 0.5, 0.};
  net.setUpdateFunc(NPP_RPROP, params);
  net.initWeights(NPP_UNIFORM, 0.5);
  std::ostringstream saved;
  saved.precision(9);
  net.saveNet(saved);
  std::string text = saved.str();
  const std::string now = "3 3 2 2 0 1 0 1 0\n", before = "3 3 2 2 0 1 0\n";  // maps, kernel, step, maps before, transposed, shared bias, loops [, shared weights, border]
  size_t at = text.find(now);
  ASSERT_NE(std::string::npos, at) << text.substr(0, 600);
  text.replace(at, now.size(), before);
  std::istringstream file(text);
  Net loaded;
  loaded.loadNet(file);
  ChannelConvolutionLayer* layer = static_cast<ChannelConvolutionLayer*>(loaded.layers[1]);
  EXPECT_TRUE(layer->shareWeights);
  EXPECT_FALSE(layer->border);
  std::vector<FTYPE> input(9 * 7 * 2), a(layer->numUnits), b(layer->numUnits);
  for (size_t i = 0; i < input.size(); i++) input[i] = (FTYPE)drand48();
  net.forwardPass(&input[0], &a[0]);
  loaded.forwardPass(&input[0], &b[0]);
  for (size_t i = 0; i < a.size(); i++) ASSERT_NEAR(a[i], b[i], 1e-5) << "output " << i;
}


// UpdateFunction::updateMany must do to many weights what operator() does to
// each of them.

TEST(UpdateOfManyWeights, EqualsTheUpdateOfEachWeight)
{
  FTYPE rprop[MAX_PARAMS] = {0.01, 0.5, 0.001}, adam[MAX_PARAMS] = {0.01, 0.9, 0.999, 1e-8};
  RPROP first(rprop);
  ADAM second(adam);
  UpdateFunction* functions[2] = {&first, &second};
  for (int f = 0; f < 2; f++) {
    srand48(97);
    const int count = 101, variables = functions[f]->getNumVariables();
    std::vector<FTYPE> w1(count), w2(count), d1(count, 0), d2(count, 0), g1(count), g2(count), v1(count * variables), v2(count * variables);
    for (int i = 0; i < count; i++) {
      w1[i] = w2[i] = (FTYPE)(drand48() - .5);
      functions[f]->initVariables(&v1[i * variables]);
      functions[f]->initVariables(&v2[i * variables]);
    }
    for (int step = 0; step < 5; step++) {
      for (int i = 0; i < count; i++) g1[i] = g2[i] = (FTYPE)(drand48() - .5);
      for (int i = 0; i < count; i++) (*functions[f])(&w1[i], &d1[i], &g1[i], &v1[i * variables]);
      functions[f]->updateMany(&w2[0], &d2[0], &g2[0], &v2[0], count);
      for (int i = 0; i < count; i++) {
        ASSERT_EQ(w1[i], w2[i]) << "function " << f << ", step " << step << ", weight " << i;
        ASSERT_EQ(0., g2[i]);
      }
    }
  }
}

TEST(UpdateOfManyWeights, SeveralThreadsGiveTheSameWeightsAsOne)
{
  std::vector<FTYPE> weights[2];
  for (int threaded = 0; threaded < 2; threaded++) {
    srand48(101);
    const int cols = 100, rows = 84, threads = 4, count = 8;
    PatternSet patterns;
    patterns.pattern_count = count;
    patterns.input_count = cols * rows;
    patterns.target_count = 5;
    patterns.name = new char*[count];
    patterns.input = new FTYPE*[count];
    patterns.target = new FTYPE*[count];
    for (int i = 0; i < count; i++) {
      patterns.name[i] = 0;
      patterns.input[i] = new FTYPE[cols * rows];
      patterns.target[i] = new FTYPE[5];
      for (int j = 0; j < cols * rows; j++) patterns.input[i][j] = (FTYPE)drand48();
      for (int j = 0; j < 5; j++) patterns.target[i][j] = (FTYPE)drand48();
    }
    Net net(threads);
    net.batchRows = 2;  // a large layer: keep few patterns per thread in memory
    net.threadedUpdate = threaded == 1;
    net.addLayer(new Full(cols, rows), true);
    net.addLayer(new Maps(6, 5, 1, 1, true, NPP_LOOPS, false), true);  // receptive fields: a weight per connection
    net.layers[1]->connectLayer(net.layers[0]);
    net.addLayer(new Full(5), true);
    net.layers[2]->connectLayer(net.layers[1]);
    FTYPE params[MAX_PARAMS] = {0.001, 0.05, 0.};
    net.setUpdateFunc(NPP_RPROP, params);
    net.initWeights(NPP_UNIFORM, 0.01);
    ChannelConvolutionLayer* layer = static_cast<ChannelConvolutionLayer*>(net.layers[1]);
    ASSERT_GE(layer->numWeights, 1000000);  // from a million weights on the threads share the update
    for (int epoch = 0; epoch < 3; epoch++) net.train(&patterns, threads, false);
    weights[threaded] = layer->weights;
  }
  for (size_t i = 0; i < weights[0].size(); i++) ASSERT_EQ(weights[0][i], weights[1][i]) << "weight " << i;
}
