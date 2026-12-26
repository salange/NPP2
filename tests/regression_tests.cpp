/* Regression tests for N++2: one group for each defect that was found and fixed.
 *
 * Build with cmake -DTESTS=ON and run ctest, or bin/npp2_tests.
 */

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "AdvancedLayerTypes.h"
#include "FullyConnectedLayer.h"
#include "PatternSet.h"
#include "npp2.h"

using namespace NPP2;

namespace {

/** A pattern set of two-dimensional inputs with unary encoded classes as targets. */
void fill(PatternSet& patterns, const std::vector<int>& classes)
{
  patterns.pattern_count = classes.size();
  patterns.input_count = 2;
  patterns.target_count = 2;
  patterns.name = new char*[classes.size()];
  patterns.input = new FTYPE*[classes.size()];
  patterns.target = new FTYPE*[classes.size()];
  for (unsigned int i = 0; i < classes.size(); i++) {
    patterns.name[i] = new char[1];
    patterns.name[i][0] = 0;
    patterns.input[i] = new FTYPE[2];
    patterns.target[i] = new FTYPE[2];
    for (int d = 0; d < 2; d++) {
      patterns.input[i][d] = patterns.target[i][d] = classes[i] == d ? 1. : 0.;
    }
  }
}

/** Two inputs, two logistic outputs: each output follows its own input. */
void buildCopyingNet(Net& net, int copies)
{
  int topology[2] = {2, 2};
  FTYPE params[MAX_PARAMS] = {0.1, 0.8, 0.};
  net.createLayers(2, topology, copies);
  net.setUpdateFunc(NPP_RPROP, params);
  net.connectLayers();
  FullyConnectedLayer* output = static_cast<FullyConnectedLayer*>(net.layers[1]);
  const FTYPE weights[6] = {-5., 10., 0.,   // bias, from input 1, from input 2
                            -5., 0., 10.};
  for (int i = 0; i < 6; i++) output->weights[i] = weights[i];
}

/** The parameters in the line "set_update_f <type> <p1> ... <p10>" of a saved net. */
std::vector<double> savedUpdateParameters(const Net& net)
{
  std::ostringstream saved;
  net.saveNet(saved);
  std::istringstream lines(saved.str());
  std::string line;
  while (std::getline(lines, line)) {
    if (line.compare(0, 12, "set_update_f") == 0) {
      std::istringstream fields(line.substr(12));
      int type;
      fields >> type;
      std::vector<double> parameters;
      double value;
      while (fields >> value) parameters.push_back(value);
      return parameters;
    }
  }
  return std::vector<double>();
}

/** Two inputs and a cross-entropy (softmax) output layer of three units with the given weights. */
void buildSoftmaxNet(Net& net, const FTYPE weights[9])
{
  std::vector<LayerArguments*> layers;
  layers.push_back(new FullyConnectedLayer::FullyConnectedLayerArguments(2));
  layers.push_back(new MultimodalCrossEntropyOutputLayer::MultimodalCrossEntropyOutputLayerArguments(3));
  net.createLayers(layers, 0, true);
  net.connectLayers();
  FullyConnectedLayer* output = static_cast<FullyConnectedLayer*>(net.layers[1]);
  for (int i = 0; i < 9; i++) output->weights[i] = weights[i];
}

}  // namespace


// Net::testWorker looked for the strongest output in the first copy's output
// vector instead of its own: the classification error of a test with several
// threads depended on whatever was propagated last with a single thread.

TEST(ClassificationErrorWithThreads, UsesTheOutputsOfEachThread)
{
  Net net;
  buildCopyingNet(net, 4);
  FTYPE classOne[2] = {1., 0.};
  net.forwardPass(classOne, net.outVec);  // leaves "class one" in the first copy

  PatternSet patterns;
  fill(patterns, std::vector<int>(8, 1));  // all of class two
  SquaredError squared;
  Error error = net.test(&patterns, 4, false, &squared);
  EXPECT_DOUBLE_EQ(0., error.classError);
}

TEST(ClassificationErrorWithThreads, MatchesTheSingleThread)
{
  Net net;
  buildCopyingNet(net, 3);
  PatternSet patterns;
  const int classes[7] = {0, 1, 1, 0, 1, 0, 0};
  fill(patterns, std::vector<int>(classes, classes + 7));
  patterns.target[2][0] = 1.;  // two patterns with the wrong class as target
  patterns.target[2][1] = 0.;
  patterns.target[5][0] = 0.;
  patterns.target[5][1] = 1.;
  SquaredError squared;
  Error single = net.test(&patterns, 1, false, &squared);
  Error threaded = net.test(&patterns, 3, false, &squared);
  EXPECT_NEAR(100. * 2 / 7, single.classError, 1e-9);
  EXPECT_NEAR(single.classError, threaded.classError, 1e-9);
  EXPECT_NEAR(single.regrError, threaded.regrError, 1e-5);
}


// Net::test answered a request for more threads than the net has copies with
// an error of zero, which reads like a perfect result. Net::train answers -1.

TEST(TestWithTooManyThreads, ReportsMinusOne)
{
  Net net;
  buildCopyingNet(net, 2);
  PatternSet patterns;
  fill(patterns, std::vector<int>(4, 0));
  SquaredError squared;
  Error error = net.test(&patterns, 5, false, &squared);
  EXPECT_DOUBLE_EQ(-1., error.regrError);
  EXPECT_DOUBLE_EQ(-1., error.classError);
}


// Net::setUpdateFunc always read MAX_PARAMS values, also behind the end of a
// shorter array: RProp has three parameters, Adam four.

TEST(UpdateFunctionParameters, RPropReadsThree)
{
  FTYPE memory[MAX_PARAMS] = {0.05, 0.5, 0.001, 777., 777., 777., 777., 777., 777., 777.};
  Net net;
  net.setUpdateFunc(NPP_RPROP, memory);  // meant as an array of three
  std::vector<double> saved = savedUpdateParameters(net);
  ASSERT_EQ((size_t)MAX_PARAMS, saved.size());
  EXPECT_NEAR(0.05, saved[0], 1e-6);
  EXPECT_NEAR(0.5, saved[1], 1e-6);
  EXPECT_NEAR(0.001, saved[2], 1e-6);
  for (int i = 3; i < MAX_PARAMS; i++) EXPECT_EQ(0., saved[i]) << "parameter " << i;
}

TEST(UpdateFunctionParameters, AdamReadsFour)
{
  FTYPE memory[MAX_PARAMS] = {0.01, 0.8, 0.99, 1e-6, 777., 777., 777., 777., 777., 777.};
  Net net;
  net.setUpdateFunc(NPP_ADAM, memory);  // meant as an array of four
  std::vector<double> saved = savedUpdateParameters(net);
  ASSERT_EQ((size_t)MAX_PARAMS, saved.size());
  EXPECT_NEAR(0.01, saved[0], 1e-6);
  EXPECT_NEAR(1e-6, saved[3], 1e-9);
  for (int i = 4; i < MAX_PARAMS; i++) EXPECT_EQ(0., saved[i]) << "parameter " << i;
}

TEST(UpdateFunctionParameters, SavedNetLoadsWithTheSameParameters)
{
  FTYPE params[3] = {0.05, 0.5, 0.001};
  Net net;
  buildCopyingNet(net, 0);
  net.setUpdateFunc(NPP_RPROP, params);
  std::stringstream file;
  net.saveNet(file);
  Net loaded;
  loaded.loadNet(file);
  EXPECT_EQ(savedUpdateParameters(net), savedUpdateParameters(loaded));
}


// The cross-entropy output layer exponentiated the net inputs as they were:
// large ones overflowed and all outputs became "not a number".

TEST(CrossEntropyOutputLayer, LargeNetInputsStayFinite)
{
  const FTYPE weights[9] = {0., 1000., 0.,   // net inputs for (1, 0.5): 1000, 500, 750
                            0., 0., 1000.,
                            0., 500., 500.};
  Net net;
  buildSoftmaxNet(net, weights);
  FTYPE input[2] = {1., 0.5};
  net.forwardPass(input, net.outVec);
  for (int i = 0; i < 3; i++) EXPECT_TRUE(std::isfinite(net.outVec[i])) << "output " << i;
  EXPECT_NEAR(1., net.outVec[0], 1e-6);
  EXPECT_NEAR(0., net.outVec[1], 1e-6);
  EXPECT_NEAR(0., net.outVec[2], 1e-6);
}

TEST(CrossEntropyOutputLayer, VeryNegativeNetInputsStayFinite)
{
  const FTYPE weights[9] = {0., -1000., 0.,   // net inputs for (1, 1): -1000, -1001, -2000
                            0., -1001., 0.,
                            0., -1000., -1000.};
  Net net;
  buildSoftmaxNet(net, weights);
  FTYPE input[2] = {1., 1.};
  net.forwardPass(input, net.outVec);
  const double e = std::exp(-1.);
  EXPECT_NEAR(1. / (1. + e), net.outVec[0], 1e-6);
  EXPECT_NEAR(e / (1. + e), net.outVec[1], 1e-6);
  EXPECT_NEAR(0., net.outVec[2], 1e-6);
}

TEST(CrossEntropyOutputLayer, OrdinaryNetInputsGiveTheSoftmax)
{
  const FTYPE weights[9] = {1., 0., 0.,   // net inputs 1, 2 and 3 from the bias alone
                            2., 0., 0.,
                            3., 0., 0.};
  Net net;
  buildSoftmaxNet(net, weights);
  FTYPE input[2] = {0.3, 0.7};
  net.forwardPass(input, net.outVec);
  const double sum = std::exp(1.) + std::exp(2.) + std::exp(3.);
  for (int i = 0; i < 3; i++) EXPECT_NEAR(std::exp(i + 1.) / sum, net.outVec[i], 1e-6);
}


// PatternSet::load_pattern left the name of a pattern without a name line
// uninitialized, and the destructor freed names with delete instead of
// delete []. The second half only shows under the address sanitizer
// (cmake -DSANITIZE=ON).

namespace {

std::string writePatternFile(const std::string& name, const std::string& patterns)
{
  std::string path = testing::TempDir() + name;
  std::ofstream file(path.c_str());
  file << "SNNS pattern definition file V1.4\ngenerated for a test\n\n"
       << "No. of patterns     : 2\nNo. of input units  : 2\nNo. of output units : 1\n\n"
       << patterns;
  return path;
}

}  // namespace

TEST(PatternFile, PatternsWithoutNamesHaveNone)
{
  std::string path = writePatternFile("npp2_unnamed.pat", "0 1\n1\n1 0\n0.5\n");
  {
    PatternSet patterns;
    ASSERT_EQ(0, patterns.load_pattern(path));
    ASSERT_EQ(2, patterns.pattern_count);
    EXPECT_EQ((char*)0, patterns.name[0]);
    EXPECT_EQ((char*)0, patterns.name[1]);
    EXPECT_FLOAT_EQ(1., patterns.input[0][1]);
    EXPECT_FLOAT_EQ(0.5, patterns.target[1][0]);
  }  // freed here
  std::remove(path.c_str());
}

TEST(PatternFile, NamesAreKeptAndFreed)
{
  std::string path = writePatternFile("npp2_named.pat", "#first\n0 1\n1\n1 0\n0\n#unused\n");
  {
    PatternSet patterns;
    ASSERT_EQ(0, patterns.load_pattern(path));
    ASSERT_EQ(2, patterns.pattern_count);
    ASSERT_NE((char*)0, patterns.name[0]);
    EXPECT_EQ(0, std::string(patterns.name[0]).compare(0, 6, "#first"));
    EXPECT_EQ((char*)0, patterns.name[1]);
  }
  std::remove(path.c_str());
}


// Net::train and Net::test created a new SquaredError with every call that
// named no error function, and never freed it. The lost memory only shows
// under the sanitizer; here: the default is one shared object and gives the
// same errors as a squared error passed by hand.

TEST(DefaultErrorFunction, IsSharedAndTheSquaredError)
{
  EXPECT_EQ(squaredError(), squaredError());
  Net net;
  buildCopyingNet(net, 2);
  PatternSet patterns;
  const int classes[4] = {0, 1, 1, 0};
  fill(patterns, std::vector<int>(classes, classes + 4));
  SquaredError squared;
  Error byHand = net.test(&patterns, 2, false, &squared);
  Error byDefault = net.test(&patterns, 2);
  EXPECT_DOUBLE_EQ(byHand.regrError, byDefault.regrError);
  EXPECT_GT(byHand.regrError, 0.);
  double before = net.train(&patterns, 2);  // one epoch with the default error function
  EXPECT_NEAR(byHand.regrError, before, 1e-6);
}
