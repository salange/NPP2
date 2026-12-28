/* Tests for DeepAutoEncoder::incrementalTrain, the training of an autoencoder
 * from the outside in, and for what it is built of: the autoencoders of its
 * stages (deriveStageNet) and the update function that holds a layer (HOLD).
 */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>

#include "ChannelConvolutionLayer.h"
#include "DeepAutoEncoder.h"
#include "FullyConnectedLayer.h"
#include "NetGenerator.h"
#include "PatternSet.h"
#include "functions.h"
#include "npp2.h"

using namespace NPP2;

namespace {

/** Patterns with one bump somewhere on a ring of units: like the slot car on
 * its track, they differ in one number only, the place of the bump. */
void fillRing(PatternSet& patterns, int count, int units)
{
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
    double place = drand48() * units;
    for (int j = 0; j < units; j++) {
      double distance = std::fabs(j - place);
      if (distance > units / 2.) distance = units - distance;
      patterns.input[i][j] = (FTYPE)(0.1 + 0.8 * std::exp(-distance * distance / 4.));
    }
  }
}

/** An autoencoder of fully connected layers: the given sizes down to the code
 * and back, RProp, weights from -0.5 to 0.5. */
Net* denseAutoencoder(const std::vector<int>& encoder, int copies = 0)
{
  std::vector<int> units(encoder);
  for (int i = (int)encoder.size() - 2; i >= 0; i--) units.push_back(encoder[i]);
  Net* net = new Net();
  net->createLayers((int)units.size(), &units[0], copies);
  net->connectLayers();
  FTYPE params[MAX_PARAMS] = {0.01, 0.1, 0.};
  net->setUpdateFunc(NPP_RPROP, params);
  net->initWeights(NPP_UNIFORM, 0.5);
  return net;
}

std::vector<int> sizes(int a, int b, int c = 0, int d = 0)
{
  std::vector<int> s;
  s.push_back(a); s.push_back(b);
  if (c) s.push_back(c);
  if (d) s.push_back(d);
  return s;
}

// a fully connected layer does not fill numWeights
int weightCount(const FullyConnectedLayer* layer) { return (layer->previousDim + 1) * layer->numUnits; }

std::vector<FTYPE> weightsOf(const Net* net, int layer)
{
  const FullyConnectedLayer* l = static_cast<const FullyConnectedLayer*>(net->layers[layer]);
  return std::vector<FTYPE>(l->weights, l->weights + weightCount(l));
}

double errorOf(Net* net, const PatternSet& patterns, int threads = 0)
{
  return net->test(&patterns, threads, true).regrError / ((double)patterns.pattern_count * net->getTopologyData().outCount);
}

}  // namespace


// HOLD is what keeps the layers of earlier stages as they are during a warm-up.

TEST(HoldFunction, KeepsTheWeightsOfItsLayerUntilItIsGivenAnotherFunction)
{
  srand48(3);
  PatternSet patterns;
  fillRing(patterns, 40, 12);
  Net* net = denseAutoencoder(sizes(12, 5) /* 12-5-12 */);
  ASSERT_EQ(3, net->getTopologyData().layerCount);
  ASSERT_GT(weightsOf(net, 1).size(), 0u);

  HOLD hold;
  net->layers[1]->setUpdateFunction(&hold);
  const std::vector<FTYPE> held = weightsOf(net, 1), free = weightsOf(net, 2);
  for (int epoch = 0; epoch < 5; epoch++) net->train(&patterns, 0, true);
  EXPECT_EQ(held, weightsOf(net, 1)) << "a held layer changed its weights";
  EXPECT_NE(free, weightsOf(net, 2)) << "the layer after a held layer did not learn";

  const FullyConnectedLayer* layer = static_cast<const FullyConnectedLayer*>(net->layers[1]);
  for (int i = 0; i < weightCount(layer); i++) {
    ASSERT_EQ((FTYPE)0, layer->dEdw[i]) << "derivatives were left summed at weight " << i << " of a held layer";
  }

  FTYPE params[MAX_PARAMS] = {0.01, 0.1, 0.};
  RPROP rprop(params);
  net->layers[1]->setUpdateFunction(&rprop);
  for (int epoch = 0; epoch < 2; epoch++) net->train(&patterns, 0, true);
  EXPECT_NE(held, weightsOf(net, 1)) << "the layer did not learn again";
  delete net;
}

TEST(HoldFunction, HoldsWithThreadsAsWell)
{
  srand48(5);
  const int threads = 3;
  PatternSet patterns;
  fillRing(patterns, 40, 12);
  Net* net = denseAutoencoder(sizes(12, 5), threads);
  HOLD hold;
  net->layers[2]->setUpdateFunction(&hold);
  const std::vector<FTYPE> held = weightsOf(net, 2), free = weightsOf(net, 1);
  for (int epoch = 0; epoch < 5; epoch++) net->train(&patterns, threads, true);
  EXPECT_EQ(held, weightsOf(net, 2));
  EXPECT_NE(free, weightsOf(net, 1)) << "the layer before a held layer did not learn: errors must pass through it";
  delete net;
}


// The autoencoder of a stage: the outermost layers of the full autoencoder.

TEST(StageNets, HaveTheOuterLayersWithTheirWeightsAndActivations)
{
  srand48(7);
  Net* net = denseAutoencoder(sizes(16, 10, 6, 2));  // 16-10-6-2-6-10-16
  net->setLayerActivationFunction(2, NPP_RELU);
  net->setLayerActivationFunction(5, NPP_RELU);
  net->setLayerActivationFunction(6, NPP_LINEAR);
  DeepAutoEncoder autoencoder(net, true);
  ASSERT_EQ(3, autoencoder.getStageCount());

  Net* first = autoencoder.deriveStageNet(0);
  ASSERT_EQ(3, first->getTopologyData().layerCount);
  EXPECT_EQ(10, first->layers[1]->numUnits);
  EXPECT_EQ(16, first->layers[2]->numUnits);
  EXPECT_EQ(weightsOf(net, 1), weightsOf(first, 1));
  EXPECT_EQ(weightsOf(net, 6), weightsOf(first, 2));
  EXPECT_EQ(NPP_LOGISTIC, first->layers[1]->actId);
  EXPECT_EQ(NPP_LINEAR, first->layers[2]->actId) << "the output layer lost its activation function";
  delete first;

  Net* second = autoencoder.deriveStageNet(1);
  ASSERT_EQ(5, second->getTopologyData().layerCount);
  EXPECT_EQ(6, second->layers[2]->numUnits);
  EXPECT_EQ(weightsOf(net, 2), weightsOf(second, 2));
  EXPECT_EQ(weightsOf(net, 5), weightsOf(second, 3));
  EXPECT_EQ(weightsOf(net, 6), weightsOf(second, 4));
  EXPECT_EQ(NPP_RELU, second->layers[2]->actId);
  EXPECT_EQ(NPP_RELU, second->layers[3]->actId);
  delete second;
}

TEST(StageNets, TheLastOneIsTheWholeAutoencoder)
{
  srand48(11);
  PatternSet patterns;
  fillRing(patterns, 5, 16);
  Net* net = denseAutoencoder(sizes(16, 10, 6, 2));
  DeepAutoEncoder autoencoder(net, true);
  Net* last = autoencoder.deriveStageNet(2);
  ASSERT_EQ(net->getTopologyData().layerCount, last->getTopologyData().layerCount);
  for (int p = 0; p < patterns.pattern_count; p++) {
    net->forwardPass(patterns.input[p], net->outVec);
    last->forwardPass(patterns.input[p], last->outVec);
    for (int i = 0; i < 16; i++) ASSERT_EQ(net->outVec[i], last->outVec[i]) << "pattern " << p << ", output " << i;
  }
  delete last;
}


// The training itself.

TEST(IncrementalTrain, TrainsAStagePerPairOfLayersAndLeavesTheTrainedAutoencoder)
{
  srand48(13);
  PatternSet patterns, others;
  fillRing(patterns, 80, 16);
  fillRing(others, 40, 16);
  Net* net = denseAutoencoder(sizes(16, 10, 6, 2));
  DeepAutoEncoder autoencoder(net, true);
  const double untrained = errorOf(net, patterns);

  std::vector<int> seenLayers;
  std::ostringstream log;
  std::vector<StageParams> params(3, StageParams(20, 60));
  std::vector<StageResult> results = autoencoder.incrementalTrain(patterns, params, &others, log, 1,
      [&](int stage, Net& stageNet) {
        EXPECT_EQ((int)seenLayers.size(), stage);
        seenLayers.push_back(stageNet.getTopologyData().layerCount);
      });

  ASSERT_EQ(3u, results.size());
  ASSERT_EQ(3u, seenLayers.size()) << "the observer was not called once per stage";
  for (int stage = 0; stage < 3; stage++) {
    EXPECT_EQ(stage, results[stage].stage);
    EXPECT_EQ(3 + 2 * stage, results[stage].layerCount);
    EXPECT_EQ(3 + 2 * stage, seenLayers[stage]);
    EXPECT_TRUE(std::isfinite(results[stage].mseEnd));
    EXPECT_LT(results[stage].mseWarmup, results[stage].mseStart + 1e-9) << "the warm-up of stage " << stage << " made it worse";
    EXPECT_LT(results[stage].mseEnd, results[stage].mseStart) << "stage " << stage << " did not learn";
    EXPECT_GT(results[stage].mseTest, 0.);
  }
  EXPECT_EQ(results[0].mseStart, results[0].mseWarmup) << "the first stage has no warm-up to report";
  EXPECT_NEAR(results[2].mseEnd, errorOf(net, patterns), 1e-6 * results[2].mseEnd)
      << "the autoencoder does not hold the weights of the last stage";
  EXPECT_LT(results[2].mseEnd, 0.5 * untrained);

  int lines = 0;
  const std::string text = log.str();
  for (size_t i = 0; i < text.size(); i++) lines += text[i] == '\n';
  EXPECT_EQ(3, lines) << "one line of results per stage expected, got:\n" << text;
}

TEST(IncrementalTrain, ReportsNoTestErrorWithoutTestPatterns)
{
  srand48(17);
  PatternSet patterns;
  fillRing(patterns, 30, 12);
  DeepAutoEncoder autoencoder(denseAutoencoder(sizes(12, 6, 2)), true);
  std::ostringstream log;
  std::vector<StageResult> results = autoencoder.incrementalTrain(patterns, std::vector<StageParams>(2, StageParams(2, 3)), 0, log);
  ASSERT_EQ(2u, results.size());
  EXPECT_EQ(-1., results[0].mseTest);
  EXPECT_EQ(-1., results[1].mseTest);
}

// In the warm-up of a stage only its two new layers learn.
TEST(IncrementalTrain, TheWarmUpHoldsTheLayersOfEarlierStages)
{
  for (int warmupOnly = 1; warmupOnly >= 0; warmupOnly--) {
    srand48(19);
    PatternSet patterns;
    fillRing(patterns, 60, 16);
    Net* net = denseAutoencoder(sizes(16, 8, 3));  // 16-8-3-8-16: layers 1 and 4 belong to the first stage, 2 and 3 to the second
    DeepAutoEncoder autoencoder(net, true);
    const std::vector<FTYPE> innerEncoder = weightsOf(net, 2), innerDecoder = weightsOf(net, 3);

    std::vector<FTYPE> outerEncoder, outerDecoder;  // as the first stage left them
    std::vector<StageParams> params;
    params.push_back(StageParams(0, 30));
    params.push_back(warmupOnly ? StageParams(15, 0) : StageParams(0, 15));
    std::ostringstream log;
    std::vector<StageResult> results = autoencoder.incrementalTrain(patterns, params, 0, log, 1,
        [&](int stage, Net& stageNet) {
          if (stage == 0) {
            outerEncoder = weightsOf(&stageNet, 1);
            outerDecoder = weightsOf(&stageNet, 2);
          }
        });
    ASSERT_EQ(2u, results.size());
    EXPECT_NE(innerEncoder, weightsOf(net, 2)) << "the new encoder layer did not learn";
    EXPECT_NE(innerDecoder, weightsOf(net, 3)) << "the new decoder layer did not learn";
    if (warmupOnly) {
      EXPECT_EQ(outerEncoder, weightsOf(net, 1)) << "the warm-up changed the encoder layer of the first stage";
      EXPECT_EQ(outerDecoder, weightsOf(net, 4)) << "the warm-up changed the decoder layer of the first stage";
      EXPECT_LT(results[1].mseWarmup, results[1].mseStart) << "the new layers did not learn in the warm-up";
      EXPECT_EQ(results[1].mseWarmup, results[1].mseEnd);
    }
    else {
      EXPECT_NE(outerEncoder, weightsOf(net, 1)) << "the layers of the first stage did not learn in the second";
      EXPECT_NE(outerDecoder, weightsOf(net, 4));
      EXPECT_EQ(results[1].mseStart, results[1].mseWarmup);
    }
  }
}

// The second stage starts from what the first one learned, not from scratch.
TEST(IncrementalTrain, AStageStartsFromTheLayersOfTheStageBefore)
{
  srand48(23);
  PatternSet patterns;
  fillRing(patterns, 60, 16);
  Net* net = denseAutoencoder(sizes(16, 8, 3));
  DeepAutoEncoder autoencoder(net, true);
  Net* untrained = autoencoder.deriveStageNet(1);
  const double fromScratch = errorOf(untrained, patterns);
  delete untrained;

  std::vector<StageParams> params;
  params.push_back(StageParams(0, 60));
  params.push_back(StageParams(40, 0));
  std::ostringstream log;
  std::vector<StageResult> results = autoencoder.incrementalTrain(patterns, params, 0, log);
  // 40 epochs for the two new layers alone, behind and in front of trained layers
  EXPECT_LT(results[1].mseWarmup, 0.5 * fromScratch);
}

TEST(IncrementalTrain, WorksWithAdamReluThreadsAndMiniBatches)
{
  srand48(29);
  const int threads = 3;
  PatternSet patterns;
  fillRing(patterns, 90, 16);
  Net* net = denseAutoencoder(sizes(16, 10, 6, 2), threads);
  for (int layer = 1; layer <= 5; layer++) net->setLayerActivationFunction(layer, NPP_RELU);
  FTYPE params[MAX_PARAMS] = {0.003, 0., 0., 0.};
  net->setUpdateFunc(NPP_ADAM, params);
  net->initWeights(NPP_GLOROT);
  DeepAutoEncoder autoencoder(net, true);
  const double untrained = errorOf(net, patterns, threads);
  std::ostringstream log;
  std::vector<StageResult> results = autoencoder.incrementalTrain(patterns, std::vector<StageParams>(3, StageParams(10, 30)), 0, log, 3);
  ASSERT_EQ(3u, results.size());
  for (int stage = 0; stage < 3; stage++) {
    EXPECT_TRUE(std::isfinite(results[stage].mseEnd));
    EXPECT_LT(results[stage].mseEnd, results[stage].mseStart) << "stage " << stage << " did not learn";
  }
  EXPECT_LT(results[2].mseEnd, untrained);
  EXPECT_NEAR(results[2].mseEnd, errorOf(net, patterns, threads), 1e-5 * results[2].mseEnd);
}

TEST(IncrementalTrain, UsesStandardParametersForStagesWithoutAny)
{
  srand48(31);
  PatternSet patterns;
  fillRing(patterns, 30, 12);
  DeepAutoEncoder autoencoder(denseAutoencoder(sizes(12, 6, 2)), true);
  std::ostringstream log;
  std::vector<StageResult> results = autoencoder.incrementalTrain(patterns, std::vector<StageParams>(), 0, log);
  ASSERT_EQ(2u, results.size());
  EXPECT_LT(results[1].mseEnd, results[1].mseStart);
}

// A net saved after a stage is a checkpoint: loaded again, the training goes
// on with the next stage as if it had never stopped.
TEST(IncrementalTrain, GoesOnFromACheckpointAtALaterStage)
{
  srand48(41);
  PatternSet patterns;
  fillRing(patterns, 60, 16);
  Net* net = denseAutoencoder(sizes(16, 10, 6, 2));
  for (int layer = 1; layer <= 5; layer++) net->setLayerActivationFunction(layer, NPP_RELU);
  net->initWeights(NPP_GLOROT);
  DeepAutoEncoder autoencoder(net, true);
  std::vector<StageParams> params(3, StageParams(5, 20));

  std::stringstream checkpoint;
  std::ostringstream log;
  std::vector<StageResult> whole = autoencoder.incrementalTrain(patterns, params, 0, log, 1,
      [&](int stage, Net&) { if (stage == 1) net->saveNet(checkpoint); });  // before the last stage
  ASSERT_EQ(3u, whole.size());

  Net* loaded = new Net();
  loaded->loadNet(checkpoint);
  for (int layer = 1; layer <= 5; layer++) {
    EXPECT_EQ((int)NPP_RELU, loaded->layers[layer]->actId) << "the checkpoint lost the activation function of layer " << layer;
  }
  DeepAutoEncoder again(loaded, true);
  int stagesSeen = 0;
  std::vector<StageResult> rest = again.incrementalTrain(patterns, params, 0, log, 1,
      [&](int stage, Net&) { EXPECT_EQ(2, stage); stagesSeen++; }, 2);
  ASSERT_EQ(1u, rest.size()) << "only the last stage was to be trained";
  EXPECT_EQ(1, stagesSeen);
  EXPECT_EQ(2, rest[0].stage);
  EXPECT_EQ(7, rest[0].layerCount);
  // the file holds the weights with a few digits only
  EXPECT_NEAR(whole[2].mseStart, rest[0].mseStart, 1e-3 * whole[2].mseStart) << "the last stage did not start from the checkpoint";
  EXPECT_LT(rest[0].mseEnd, rest[0].mseStart);
  EXPECT_NEAR(rest[0].mseEnd, errorOf(loaded, patterns), 1e-6 * rest[0].mseEnd);
}

// A stage can have its own, smaller rates: for the warm-up of its new layers
// and for the training of all its layers.
TEST(IncrementalTrain, AStageCanHaveItsOwnRates)
{
  for (int warmupOnly = 1; warmupOnly >= 0; warmupOnly--) {
    double largest[2] = {0., 0.};  // largest change of a weight of the new encoder layer: with the net's rate, with a tiny one
    for (int tiny = 0; tiny < 2; tiny++) {
      srand48(43);
      PatternSet patterns;
      fillRing(patterns, 60, 16);
      Net* net = denseAutoencoder(sizes(16, 8, 3));
      FTYPE adam[MAX_PARAMS] = {0.003, 0., 0., 0.};
      net->setUpdateFunc(NPP_ADAM, adam);
      DeepAutoEncoder autoencoder(net, true);
      const std::vector<FTYPE> before = weightsOf(net, 2);
      const FTYPE rate = tiny ? 1e-6 : 0.;
      std::vector<StageParams> params;
      params.push_back(StageParams(0, 10));
      params.push_back(warmupOnly ? StageParams(5, 0, rate, 0.) : StageParams(0, 5, 0., rate));
      std::ostringstream log;
      autoencoder.incrementalTrain(patterns, params, 0, log);
      const std::vector<FTYPE> after = weightsOf(net, 2);
      for (size_t i = 0; i < before.size(); i++) largest[tiny] = std::max(largest[tiny], (double)std::fabs(after[i] - before[i]));
    }
    // Adam moves a weight by about its rate per update: 5 updates here
    EXPECT_GT(largest[0], 1e-3) << (warmupOnly ? "warm-up" : "all layers");
    EXPECT_GT(largest[1], 0.) << (warmupOnly ? "warm-up" : "all layers");
    EXPECT_LT(largest[1], 1e-5) << "the rate of the stage was not used (" << (warmupOnly ? "warm-up" : "all layers") << ")";
  }
}

// With one rate for the warm-up and another one for all layers, the layers of
// the earlier stages are held in the warm-up and learn afterwards.
TEST(IncrementalTrain, HoldsInTheWarmUpAlsoWithRatesOfItsOwn)
{
  srand48(47);
  PatternSet patterns;
  fillRing(patterns, 60, 16);
  Net* net = denseAutoencoder(sizes(16, 8, 3));
  FTYPE adam[MAX_PARAMS] = {0.003, 0., 0., 0.};
  net->setUpdateFunc(NPP_ADAM, adam);
  DeepAutoEncoder autoencoder(net, true);
  std::vector<FTYPE> outer, outerAfterWarmup;
  std::vector<StageParams> params;
  params.push_back(StageParams(0, 10));
  params.push_back(StageParams(4, 4, 1e-4, 1e-5));
  std::ostringstream log;
  autoencoder.incrementalTrain(patterns, params, 0, log, 1,
      [&](int stage, Net& stageNet) { if (stage == 0) outer = weightsOf(&stageNet, 1); }, 0,
      [&](int stage, int epoch, bool, double, Net& stageNet) { if (stage == 1 && epoch == 3) outerAfterWarmup = weightsOf(&stageNet, 1); });
  EXPECT_EQ(outer, outerAfterWarmup) << "the warm-up changed the encoder layer of the first stage";
  EXPECT_NE(outer, weightsOf(net, 1)) << "the encoder layer of the first stage did not learn after the warm-up";
}

TEST(IncrementalTrain, CallsTheEpochObserverAfterEveryEpoch)
{
  srand48(53);
  PatternSet patterns;
  fillRing(patterns, 40, 12);
  DeepAutoEncoder autoencoder(denseAutoencoder(sizes(12, 6, 2)), true);
  std::vector<int> stages, epochs;
  std::vector<bool> warmups;
  std::vector<double> errors;
  std::ostringstream log;
  std::vector<StageResult> results = autoencoder.incrementalTrain(patterns, std::vector<StageParams>(2, StageParams(3, 4)), 0, log, 1,
      DeepAutoEncoder::StageObserver(), 0,
      [&](int stage, int epoch, bool warmup, double mse, Net& stageNet) {
        EXPECT_EQ(3 + 2 * stage, stageNet.getTopologyData().layerCount);
        stages.push_back(stage); epochs.push_back(epoch); warmups.push_back(warmup); errors.push_back(mse);
      });
  ASSERT_EQ(14u, stages.size()) << "7 epochs in each of the 2 stages";
  for (int i = 0; i < 14; i++) {
    EXPECT_EQ(i / 7, stages[i]);
    EXPECT_EQ(i % 7, epochs[i]);
    EXPECT_EQ(i >= 7 && i < 10, (bool)warmups[i]) << "only the first 3 epochs of the second stage are warm-up";
    EXPECT_TRUE(std::isfinite(errors[i]));
    EXPECT_GT(errors[i], 0.);
  }
  // the error an epoch measures while it trains is the one of the weights before it
  EXPECT_NEAR(results[0].mseStart, errors[0], 1e-6 * errors[0]);
  EXPECT_LT(errors[6], errors[0]);
}

// pretrain, the older way of training in stages, trains each pair of layers
// in a small autoencoder of its own. That one has to have the units of the
// net: it used to have logistic units always, and an autoencoder of ReLU
// units came out of the pretraining far worse than a net that answers every
// pattern with the mean of all patterns.
TEST(Pretrain, TrainsEachPairOfLayersWithTheUnitsOfTheNet)
{
  ASSERT_EQ(0, chdir(testing::TempDir().c_str()));  // pretraining writes its nets into the working directory
  for (int relu = 0; relu < 2; relu++) {
    srand48(59);
    PatternSet patterns;
    fillRing(patterns, 80, 16);
    Net* net = denseAutoencoder(sizes(16, 10, 6, 2));
    if (relu) {
      for (int layer = 1; layer <= 5; layer++) net->setLayerActivationFunction(layer, layer == 3 ? NPP_LINEAR : NPP_RELU);
    }
    DeepAutoEncoder autoencoder(net, true);
    autoencoder.pretrain(patterns, std::vector<CascadeParams>(3, CascadeParams(0.05, 150)));

    double ofTheMean = 0.;  // error of answering every pattern with the mean of all
    for (int j = 0; j < 16; j++) {
      double mean = 0.;
      for (int i = 0; i < 80; i++) mean += patterns.input[i][j] / 80.;
      for (int i = 0; i < 80; i++) ofTheMean += (patterns.input[i][j] - mean) * (patterns.input[i][j] - mean) / (80. * 16.);
    }
    EXPECT_LT(errorOf(net, patterns), 1.2 * ofTheMean) << (relu ? "ReLU units with a linear code" : "logistic units");
  }
}

// The nets of the generator: convolution layers with channels, mirrored by
// transposed ones, around fully connected layers.
TEST(IncrementalTrain, WorksForConvolutionAutoencodersOfTheGenerator)
{
  srand48(37);
  const int cols = 10, rows = 8, threads = 2;
  PatternSet patterns;
  fillRing(patterns, 30, cols * rows);
  ChannelConvolutionNetGenerator generator(cols, rows, 1, threads);
  generator.addConvolution(3, 3, 1);
  generator.addConvolution(2, 3, 2);
  Net* net = generator.generateNet(6);
  FTYPE params[MAX_PARAMS] = {0.001, 0.05, 0.};
  net->setUpdateFunc(NPP_RPROP, params);
  DeepAutoEncoder autoencoder(net, true);
  const int stages = autoencoder.getStageCount();
  ASSERT_EQ((net->getTopologyData().layerCount - 1) / 2, stages);
  std::ostringstream log;
  std::vector<StageResult> results = autoencoder.incrementalTrain(patterns, std::vector<StageParams>(stages, StageParams(3, 6)), 0, log);
  ASSERT_EQ((size_t)stages, results.size());
  for (int stage = 0; stage < stages; stage++) {
    EXPECT_TRUE(std::isfinite(results[stage].mseEnd)) << "stage " << stage;
    EXPECT_GT(results[stage].mseEnd, 0.);
  }
  EXPECT_NEAR(results.back().mseEnd, errorOf(net, patterns, threads), 1e-5 * results.back().mseEnd);
}
