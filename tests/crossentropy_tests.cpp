/* Tests for the cross-entropy output layer working on several patterns at
 * once, for its error calculated from the net inputs, and for error functions
 * called once per pattern.
 */

#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "AdvancedLayerTypes.h"
#include "FullyConnectedLayer.h"
#include "PatternSet.h"
#include "npp2.h"

using namespace NPP2;

namespace {

typedef FullyConnectedLayer::FullyConnectedLayerArguments FullArguments;
typedef MultimodalCrossEntropyOutputLayer::MultimodalCrossEntropyOutputLayerArguments SoftmaxArguments;

/** inputs, a hidden layer if wanted, and a cross-entropy layer of the given number of classes */
void build(Net& net, int inputs, int hidden, int classes, int copies)
{
  std::vector<LayerArguments*> layers;
  layers.push_back(new FullArguments(inputs));
  if (hidden) layers.push_back(new FullArguments(hidden));
  layers.push_back(new SoftmaxArguments(classes));
  net.createLayers(layers, copies, true);
  FTYPE params[MAX_PARAMS] = {0.01, 0.5, 0.};
  net.setUpdateFunc(NPP_RPROP, params);
  net.connectLayers();
  net.initWeights(NPP_UNIFORM, 0.5);
}

/** points in the plane in three classes: left, right and top */
void fillClasses(PatternSet& patterns, int count)
{
  patterns.pattern_count = count;
  patterns.input_count = 2;
  patterns.target_count = 3;
  patterns.name = new char*[count];
  patterns.input = new FTYPE*[count];
  patterns.target = new FTYPE*[count];
  for (int i = 0; i < count; i++) {
    int kind = i % 3;
    patterns.name[i] = 0;
    patterns.input[i] = new FTYPE[2];
    patterns.target[i] = new FTYPE[3];
    patterns.input[i][0] = (kind == 0 ? -1. : kind == 1 ? 1. : 0.) + 0.3 * (drand48() - .5);
    patterns.input[i][1] = (kind == 2 ? 1. : -0.5) + 0.3 * (drand48() - .5);
    for (int d = 0; d < 3; d++) patterns.target[i][d] = d == kind ? 1. : 0.;
  }
}

}  // namespace


TEST(CrossEntropyBatch, SeveralPatternsAtOnceGiveTheSameAsOneByOne)
{
  srand48(41);
  const int inputs = 7, classes = 5, rows = 4, copy = 1;
  Net single, batch;
  build(single, inputs, 0, classes, 0);
  build(batch, inputs, 0, classes, copy);
  FullyConnectedLayer *a = static_cast<FullyConnectedLayer*>(single.layers[1]), *b = static_cast<FullyConnectedLayer*>(batch.layers[1]);
  for (int i = 0; i < a->numWeights; i++) b->weights[i] = a->weights[i];
  BasicLayerType *inA = single.layers[0], *inB = batch.layers[0];
  
  std::vector<std::vector<FTYPE> > outputs, dedouts;
  for (int r = 0; r < rows; r++) {
    for (int i = 1; i <= inputs; i++) inA->out[i] = inB->out[inB->copyPos(copy) + r * (inputs + 1) + i] = (FTYPE)(4. * drand48() - 2.);
    a->forwardPass(&inA->out[0], 0, 1);
    outputs.push_back(std::vector<FTYPE>(&a->out[1], &a->out[1] + classes));
    for (int i = 1; i <= classes; i++) a->dEdo[i] = b->dEdo[b->copyPos(copy) + r * (classes + 1) + i] = a->out[i] - (i == 1 + r % classes);
    a->backwardPass(&inA->dEdo[1], 0, 1);
    dedouts.push_back(std::vector<FTYPE>(&inA->dEdo[1], &inA->dEdo[1] + inputs));
  }
  
  b->forwardPass(&inB->out[inB->copyPos(copy)], copy, rows);
  b->backwardPass(&inB->dEdo[inB->copyPos(copy) + 1], copy, rows);
  for (int r = 0; r < rows; r++) {
    double sum = 0.;
    for (int i = 0; i < classes; i++) {
      FTYPE out = b->out[b->copyPos(copy) + r * (classes + 1) + 1 + i];
      ASSERT_NEAR(outputs[r][i], out, 1e-5) << "output " << i << " of pattern " << r;
      sum += out;
    }
    EXPECT_NEAR(1., sum, 1e-5);
    for (int i = 0; i < inputs; i++) {
      ASSERT_NEAR(dedouts[r][i], inB->dEdo[inB->copyPos(copy) + r * (inputs + 1) + 1 + i], 1e-4) << "dedout " << i << " of pattern " << r;
    }
  }
  for (int i = 0; i < a->numWeights; i++) {
    ASSERT_NEAR(a->dEdw[i], b->dEdw[(size_t)a->numWeights * copy + i], 1e-4 * (1. + std::fabs(a->dEdw[i]))) << "weight " << i;
  }
}


TEST(CrossEntropyError, IsTheNegativeLogOfTheTargetsOutput)
{
  srand48(43);
  Net net;
  build(net, 4, 0, 3, 0);
  FTYPE input[4] = {0.3, -0.8, 0.5, 0.1}, target[3] = {0, 1, 0}, output[3];
  net.forwardPass(input, output);
  double error = 0.;
  ASSERT_TRUE(net.layers[1]->patternError(target, 0, 0, true, error));
  EXPECT_NEAR(-std::log(output[1]), error, 1e-5);
  for (int i = 0; i < 3; i++) EXPECT_NEAR(output[i] - target[i], net.layers[1]->dEdo[1 + i], 1e-6);
  
  FTYPE soft[3] = {0.25, 0.5, 0.25};  // targets between 0 and 1: as MultimodalCrossEntropy defines it
  MultimodalCrossEntropy function;
  double expected = 0., fromNetInputs = 0.;
  for (int i = 0; i < 3; i++) expected += function.error(output[i], soft[i]);
  net.layers[1]->patternError(soft, 0, 0, false, fromNetInputs);
  EXPECT_NEAR(expected, fromNetInputs, 1e-5);
}

TEST(CrossEntropyError, StaysFiniteWhereTheOutputRoundsToZero)
{
  Net net;
  build(net, 2, 0, 3, 0);
  FullyConnectedLayer* layer = static_cast<FullyConnectedLayer*>(net.layers[1]);
  const FTYPE weights[9] = {0., 2000., 0.,   // net inputs for (1, 0): 2000, 0, -500
                            0., 0., 0.,
                            0., -500., 0.};
  for (int i = 0; i < 9; i++) layer->weights[i] = weights[i];
  FTYPE input[2] = {1., 0.}, target[3] = {0, 0, 1}, output[3];
  net.forwardPass(input, output);
  ASSERT_EQ(0., output[2]);  // the output of the target class has rounded to zero
  MultimodalCrossEntropy function;
  EXPECT_FALSE(std::isfinite(function.error(output[2], target[2])));  // the error from the output is infinite
  double error = 0.;
  net.layers[1]->patternError(target, 0, 0, false, error);
  EXPECT_NEAR(2500., error, 1e-2);  // from the net inputs: 2000 - (-500)
}

TEST(CrossEntropyError, IsWhatTrainAndTestReportWhateverFunctionIsGiven)
{
  srand48(47);
  PatternSet patterns;
  fillClasses(patterns, 30);
  Net net;
  build(net, 2, 6, 3, 2);
  double expected = 0.;
  for (int i = 0; i < patterns.pattern_count; i++) {
    FTYPE output[3];
    net.forwardPass(patterns.input[i], output);
    for (int d = 0; d < 3; d++) if (patterns.target[i][d] == 1.) expected -= std::log(output[d]);
  }
  SquaredError squared;
  Error single = net.test(&patterns, 1, false, &squared);
  Error threaded = net.test(&patterns, 2, false, &squared);
  EXPECT_NEAR(expected, single.regrError, 1e-3);
  EXPECT_NEAR(expected, threaded.regrError, 1e-3);
  EXPECT_NEAR(expected, net.train(&patterns, 2), 1e-3);  // the error before the first update, with the default function
}

TEST(CrossEntropyNet, LearnsThreeClasses)
{
  srand48(53);
  PatternSet patterns;
  fillClasses(patterns, 90);
  Net net;
  build(net, 2, 8, 3, 3);
  double first = net.train(&patterns, 3), last = first;
  for (int epoch = 1; epoch < 100; epoch++) last = net.train(&patterns, 3);
  Error error = net.test(&patterns, 3);
  EXPECT_LT(last, 0.1 * first);
  EXPECT_DOUBLE_EQ(0., error.classError);
}


namespace {

/** An error function that only has what every error function must have. */
class AbsoluteError : public ErrorFunction {
public:
  FTYPE error(FTYPE output, FTYPE target) const { return std::fabs(output - target); }
  FTYPE deriv(FTYPE output, FTYPE target) const { return output > target ? 1. : -1.; }
};

void expectPatternEqualsUnits(const ErrorFunction& function, const char* name)
{
  srand48(59);
  const int count = 37;
  std::vector<FTYPE> output(count), target(count), dedo(count);
  for (int i = 0; i < count; i++) { output[i] = (FTYPE)(0.05 + 0.9 * drand48()); target[i] = i % 3 ? 0. : 1.; }
  double expected = 5., total = 5., withoutDerivative = 5.;  // added to what is there already
  for (int i = 0; i < count; i++) expected += function.error(output[i], target[i]);
  function.pattern(&output[0], &target[0], &dedo[0], count, total);
  function.pattern(&output[0], &target[0], 0, count, withoutDerivative);
  EXPECT_DOUBLE_EQ(expected, total) << name;
  EXPECT_DOUBLE_EQ(expected, withoutDerivative) << name;
  for (int i = 0; i < count; i++) ASSERT_EQ(function.deriv(output[i], target[i]), dedo[i]) << name << ", output " << i;
}

}  // namespace

TEST(ErrorOfAPattern, EqualsTheErrorsOfItsOutputs)
{
  expectPatternEqualsUnits(SquaredError(), "SquaredError");
  expectPatternEqualsUnits(UnimodalCrossEntropy(), "UnimodalCrossEntropy");
  expectPatternEqualsUnits(MultimodalCrossEntropy(), "MultimodalCrossEntropy");
  expectPatternEqualsUnits(AbsoluteError(), "an error function of the user");
}

TEST(ErrorOfAPattern, UserFunctionsStillTrain)
{
  srand48(61);
  PatternSet patterns;
  fillClasses(patterns, 30);
  int topology[3] = {2, 6, 3};
  Net net;
  net.createLayers(3, topology, 2);
  FTYPE params[MAX_PARAMS] = {0.01, 0.5, 0.};
  net.setUpdateFunc(NPP_RPROP, params);
  net.connectLayers();
  net.initWeights(NPP_UNIFORM, 0.5);
  AbsoluteError absolute;
  double first = net.train(&patterns, 2, false, &absolute), last = first;
  for (int epoch = 1; epoch < 60; epoch++) last = net.train(&patterns, 2, false, &absolute);
  EXPECT_LT(last, 0.5 * first);
}
