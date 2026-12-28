/*  train_live.cpp
 *
 *  Purpose: Trains an autoencoder of fully connected layers on images from the
 *           outside in (DeepAutoEncoder::incrementalTrain) and writes its
 *           errors to a file while it trains, one line of JSON per epoch.
 *           The viewer next to this file (viewer/, Python) follows that file
 *           and draws the learning curves in a web browser while the
 *           training runs.
 *
 *  Examplary usage (after "make install", from examples/carrera):
 *
 *  > ../../bin/train_live images.list --threads 8 --log run.jsonl
 *
 *  and in a second terminal:
 *
 *  > cd demo_src/live_training/viewer
 *  > uv run server.py ../../../examples/carrera/run.jsonl
 *
 *  A net can be saved after every stage (--save-checkpoints) and a later run
 *  can go on from such a file with the next stage (--load, --first-stage),
 *  for example to try several ways of putting in the innermost layers
 *  without training the outer ones again. See README.md in this directory.
 */

#include "npp2.h"
#include "DeepAutoEncoder.h"
#include "PatternSet.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace NPP2;
using namespace std;

static void usage(const char* program)
{
  cerr << "usage: " << program << " image_list_file [options]\n"
       << "  the images are binary grey maps (PGM, P5) of one size; every second one is trained on\n"
       << "  --log file            file the errors are written to, a line of JSON per epoch (training.jsonl)\n"
       << "  --name text           name of the run in the viewer (the name of the log file)\n"
       << "  --threads n           threads to train with (4)\n"
       << "  --hidden a,b,c        units of the encoder's hidden layers, the decoder mirrors them (256,64,16)\n"
       << "  --code n              units of the code layer in the middle (2)\n"
       << "  --recipe name         old: logistic units, RProp, uniform first weights (default)\n"
       << "                        modern: ReLU units and a logistic output layer, Adam, Glorot's first weights\n"
       << "                        modern-linear: as modern, with linear code units\n"
       << "  --update rule         rprop or adam, if it is not to be the one of the recipe\n"
       << "  --rate r              Adam's learning rate or RProp's first step (0.001)\n"
       << "  --updates n           weight updates per epoch (RProp: 1, Adam: 10)\n"
       << "  --warmup n            epochs in which only the two new layers of a stage learn (50)\n"
       << "  --epochs n            epochs in which all layers of a stage learn (150)\n"
       << "  --warmup-rate r       rate of the warm-up, if it is to differ from --rate\n"
       << "  --last-warmup n, --last-epochs n, --last-warmup-rate r, --last-rate r\n"
       << "                        the same for the innermost stage, if it is to differ\n"
       << "  --seed n              seed of the first weights (1)\n"
       << "  --test-every n        epochs between two measurements on the images not trained on (10)\n"
       << "  --save-checkpoints p  save the net after every stage as p.stage<n>.net\n"
       << "  --load file           take the weights from a saved net before training\n"
       << "  --first-stage n       start with stage n (0 is the outermost); the layers of the stages\n"
       << "                        before it are taken as trained, as in a net of --save-checkpoints\n"
       << "  --reconstructions p   write the images not trained on and what the net makes of them\n"
       << "                        as raw 32 bit floats: p.original.f32, p.final.f32, and the codes\n"
       << "                        of these images: p.code.f32\n";
}

/** reads a binary portable grey map */
static bool readGrayMap(const string& filename, vector<FTYPE>& pixels, int& width, int& height)
{
  ifstream file(filename.c_str(), ios::binary);
  string magic;
  int maximum;
  if (!(file >> magic >> width >> height >> maximum) || magic != "P5" || maximum > 255) {
    return false;
  }
  file.get();  // exactly one whitespace before the binary data
  vector<unsigned char> bytes(width * height);
  file.read((char*)&bytes[0], bytes.size());
  if (!file) {
    return false;
  }
  pixels.resize(bytes.size());
  for (size_t i=0; i < bytes.size(); i++) {
    pixels[i] = bytes[i] / (FTYPE)maximum;
  }
  return true;
}

/** makes a pattern set of every second image of the list, starting with the given one */
static PatternSet* createPatternSet(const vector<string>& filenames, int start, int& width, int& height)
{
  PatternSet* set = new PatternSet();
  set->pattern_count = (filenames.size() - start + 1) / 2;
  set->target_count = 1;
  set->name = 0;
  set->input = new FTYPE* [set->pattern_count];
  set->target = new FTYPE* [set->pattern_count];
  for (int p=0; p < set->pattern_count; p++) {
    vector<FTYPE> pixels;
    if (!readGrayMap(filenames[start + 2*p], pixels, width, height)) {
      cerr << "Could not read " << filenames[start + 2*p] << endl;
      exit(1);
    }
    set->input_count = pixels.size();
    set->input[p] = new FTYPE [pixels.size()];
    set->target[p] = new FTYPE [1];
    set->target[p][0] = 0;
    for (size_t i=0; i < pixels.size(); i++) {
      set->input[p][i] = pixels[i];
    }
  }
  return set;
}

/** mean squared error per pixel of reproducing the patterns */
static double mse(Net& net, const PatternSet& set, int threads)
{
  return net.test(&set, threads, true).regrError / ((double)set.pattern_count * set.input_count);
}

static void writeImages(Net* net, const PatternSet& set, const string& filename)
{
  ofstream out(filename.c_str(), ios::binary);
  vector<float> row(set.input_count);
  for (int p=0; p < set.pattern_count; p++) {
    if (net) {
      net->forwardPass(set.input[p], net->outVec);
    }
    for (int i=0; i < set.input_count; i++) {
      row[i] = net ? net->outVec[i] : set.input[p][i];
    }
    out.write((const char*)&row[0], row.size() * sizeof(float));
  }
}

/** writes the activations of the code layer for every pattern: what the autoencoder keeps of an image */
static void writeCodes(Net& net, int codeLayer, const PatternSet& set, const string& filename)
{
  ofstream out(filename.c_str(), ios::binary);
  const int units = net.layers[codeLayer]->numUnits;
  vector<float> row(units);
  for (int p=0; p < set.pattern_count; p++) {
    net.forwardPass(set.input[p], net.outVec);
    for (int i=0; i < units; i++) {
      row[i] = net.layers[codeLayer]->out[i+1];  // the first value of a layer's row is the constant 1 of the bias
    }
    out.write((const char*)&row[0], row.size() * sizeof(float));
  }
}

static string quoted(const string& text)
{
  string result = "\"";
  for (size_t i=0; i < text.size(); i++) {
    if (text[i] == '"' || text[i] == '\\') result += '\\';
    if ((unsigned char)text[i] >= 32) result += text[i];
  }
  return result + "\"";
}

int main(int argc, char* argv[])
{
  if (argc < 2 || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")) {
    usage(argv[0]);
    return 1;
  }
  map<string, string> option;
  for (int i=2; i < argc; i += 2) {
    if (strncmp(argv[i], "--", 2) || i+1 >= argc) {
      cerr << "Do not understand " << argv[i] << endl;
      usage(argv[0]);
      return 1;
    }
    option[argv[i]+2] = argv[i+1];
  }
  auto text = [&](const string& name, const string& standard) { return option.count(name) ? option[name] : standard; };
  auto number = [&](const string& name, double standard) { return option.count(name) ? atof(option[name].c_str()) : standard; };

  const string logName = text("log", "training.jsonl");
  const string recipe = text("recipe", "old");
  if (recipe != "old" && recipe != "modern" && recipe != "modern-linear") {
    cerr << "Do not know the recipe " << recipe << endl;
    return 1;
  }
  const bool modern = recipe != "old";
  const int threads = (int)number("threads", 4);
  const int code = (int)number("code", 2);
  const double rate = number("rate", 0.001);
  const string update = text("update", modern ? "adam" : "rprop");
  if (update != "adam" && update != "rprop") {
    cerr << "Do not know the update rule " << update << endl;
    return 1;
  }
  const int updates = (int)number("updates", update == "adam" ? 10 : 1);
  const int testEvery = (int)number("test-every", 10);
  const int firstStage = (int)number("first-stage", 0);

  // the images
  ifstream list(argv[1]);
  if (!list) {
    cerr << "Could not read the list of images " << argv[1] << endl;
    return 1;
  }
  vector<string> filenames;
  for (string name; list >> name;) {
    filenames.push_back(name);
  }
  int width = 0, height = 0;
  PatternSet* train = createPatternSet(filenames, 0, width, height);
  PatternSet* test = createPatternSet(filenames, 1, width, height);
  srand48(4711);  // a fixed random order, so that the mini-batches are not stretches of a film
  for (int i = train->pattern_count-1; i > 0; i--) {
    swap(train->input[i], train->input[lrand48() % (i+1)]);
  }

  // the autoencoder: the hidden layers down to the code and back
  vector<int> units(1, width * height);
  {
    istringstream hidden(text("hidden", "256,64,16"));
    for (string part; getline(hidden, part, ',');) {
      units.push_back(atoi(part.c_str()));
    }
  }
  units.push_back(code);
  for (int i = (int)units.size()-2; i >= 0; i--) {
    units.push_back(units[i]);
  }
  const int last = units.size()-1, codeLayer = last / 2;

  Net* net = new Net();
  net->createLayers(units.size(), &units[0], threads);
  net->connectLayers();
  srand48((long)number("seed", 1));
  if (modern) {
    for (int layer=1; layer < last; layer++) {  // the output layer stays logistic: pixels are from 0 to 1
      net->setLayerActivationFunction(layer, layer == codeLayer && recipe == "modern-linear" ? NPP_LINEAR : NPP_RELU);
    }
  }
  if (update == "rprop") {
    FTYPE params[MAX_PARAMS] = {(FTYPE)rate, 0.05, 0., 0., 0., 0., 0., 0., 0., 0.};  // RProp: first step, largest step, no decay
    net->setUpdateFunc(NPP_RPROP, params);
  }
  else {
    FTYPE params[MAX_PARAMS] = {(FTYPE)rate, 0., 0., 0., 0., 0., 0., 0., 0., 0.};    // Adam: learning rate, the rest as usual
    net->setUpdateFunc(NPP_ADAM, params);
  }
  if (modern) {
    net->initWeights(NPP_GLOROT);
  }
  else {
    net->initWeights(NPP_UNIFORM, 0.1);
  }
  if (option.count("load")) {  // only the weights are taken: the net keeps its threads and its recipe
    Net saved;
    saved.loadNet(option["load"]);
    if (saved.getTopologyData().layerCount != (int)units.size()) {
      cerr << option["load"] << " holds a net of " << saved.getTopologyData().layerCount << " layers, not of " << units.size() << endl;
      return 1;
    }
    for (int layer=1; layer <= last; layer++) {
      if (saved.layers[layer]->numUnits != units[layer]) {
        cerr << "Layer " << layer << " of " << option["load"] << " has " << saved.layers[layer]->numUnits << " units, not " << units[layer] << endl;
        return 1;
      }
      net->layers[layer]->copyWeights(saved.layers[layer]);
    }
  }

  DeepAutoEncoder autoencoder(net, true);
  const int stages = autoencoder.getStageCount();
  if (firstStage < 0 || firstStage >= stages) {
    cerr << "There are the stages 0 to " << stages-1 << endl;
    return 1;
  }
  vector<StageParams> params(stages, StageParams((int)number("warmup", 50), (int)number("epochs", 150), (FTYPE)number("warmup-rate", 0), 0));
  StageParams& innermost = params[stages-1];
  innermost.warmupEpochs = (int)number("last-warmup", innermost.warmupEpochs);
  innermost.epochs = (int)number("last-epochs", innermost.epochs);
  innermost.warmupRate = (FTYPE)number("last-warmup-rate", innermost.warmupRate);
  innermost.rate = (FTYPE)number("last-rate", innermost.rate);

  // the log: one line of JSON per event, written out at once, so that the viewer can follow
  ofstream log(logName.c_str());
  if (!log) {
    cerr << "Could not write to " << logName << endl;
    return 1;
  }
  log << setprecision(8);
  log << "{\"type\":\"run\",\"name\":" << quoted(text("name", logName)) << ",\"recipe\":" << quoted(recipe) << ",\"units\":[";
  for (size_t i=0; i < units.size(); i++) {
    log << (i ? "," : "") << units[i];
  }
  log << "],\"train\":" << train->pattern_count << ",\"test\":" << test->pattern_count << ",\"update\":" << quoted(update) << ",\"updates\":" << updates
      << ",\"threads\":" << threads << ",\"rate\":" << rate << ",\"stages\":" << stages << ",\"first_stage\":" << firstStage << "}" << endl;

  int epochOffset = 0;  // epochs are counted through all stages, also those a loaded net has behind it
  for (int stage=0; stage < firstStage; stage++) {
    epochOffset += params[stage].warmupEpochs + params[stage].epochs;
  }
  int epochsDone = epochOffset;
  auto begin = chrono::steady_clock::now();

  auto afterEpoch = [&](int stage, int epoch, bool warmup, double error, Net& stageNet) {
    const StageParams& p = params[stage];
    const int epochsOfStage = p.warmupEpochs + p.epochs;
    if (epoch == 0) {
      log << "{\"type\":\"stage\",\"stage\":" << stage << ",\"epoch\":" << epochsDone << ",\"code\":" << units[stage+1]
          << ",\"layers\":" << stageNet.getTopologyData().layerCount << ",\"warmup_epochs\":" << (stage ? p.warmupEpochs : 0)
          << ",\"epochs\":" << epochsOfStage << ",\"warmup_rate\":" << (p.warmupRate > 0 ? p.warmupRate : rate)
          << ",\"rate\":" << (p.rate > 0 ? p.rate : rate) << "}" << endl;
    }
    // the error of an epoch is measured while it trains: it belongs to the weights before the epoch
    log << "{\"type\":\"epoch\",\"epoch\":" << epochsDone << ",\"stage\":" << stage << ",\"warmup\":" << (warmup ? "true" : "false")
        << ",\"mse\":" << error;
    epochsDone++;
    log << "}" << endl;
    if (testEvery > 0 && ((epoch+1) % testEvery == 0 || epoch+1 == epochsOfStage || (warmup && epoch+1 == p.warmupEpochs))) {
      log << "{\"type\":\"test\",\"epoch\":" << epochsDone << ",\"stage\":" << stage << ",\"mse_test\":" << mse(stageNet, *test, threads);
      if (stage > 0) {
        // what the layers of the earlier stages still make of the images without the two new layers between them:
        // it shows whether they keep what they have learned while the new layers find their place
        DeepAutoEncoder ofStage(&stageNet, false);
        Net* outer = ofStage.deriveStageNet(stage-1);
        log << ",\"mse_outer\":" << mse(*outer, *test, threads);
        delete outer;
      }
      log << ",\"seconds\":" << chrono::duration<double>(chrono::steady_clock::now() - begin).count() << "}" << endl;
    }
  };
  auto afterStage = [&](int stage, Net& stageNet) {
    const double errorTrain = mse(stageNet, *train, threads), errorTest = mse(stageNet, *test, threads);
    log << "{\"type\":\"stage_end\",\"stage\":" << stage << ",\"epoch\":" << epochsDone << ",\"mse\":" << errorTrain
        << ",\"mse_test\":" << errorTest << "}" << endl;
    if (option.count("save-checkpoints")) {  // the autoencoder already holds the weights of this stage
      ostringstream filename;
      filename << option["save-checkpoints"] << ".stage" << stage << ".net";
      net->saveNet(filename.str());
    }
  };

  cout << "Training " << stages - firstStage << " stages on " << train->pattern_count << " images of " << width << "x" << height
       << " pixels, errors go to " << logName << endl;
  autoencoder.incrementalTrain(*train, params, test, cout, updates, afterStage, firstStage, afterEpoch);

  const double seconds = chrono::duration<double>(chrono::steady_clock::now() - begin).count();
  const double errorTrain = mse(*net, *train, threads), errorTest = mse(*net, *test, threads);
  log << "{\"type\":\"done\",\"epoch\":" << epochsDone << ",\"mse\":" << errorTrain << ",\"mse_test\":" << errorTest
      << ",\"seconds\":" << seconds << "}" << endl;
  cout << "Done after " << seconds << " seconds: MSE " << errorTrain << " on the images trained on, " << errorTest << " on the others" << endl;

  if (option.count("reconstructions")) {
    writeImages(0, *test, option["reconstructions"] + ".original.f32");
    writeImages(net, *test, option["reconstructions"] + ".final.f32");
    writeCodes(*net, codeLayer, *test, option["reconstructions"] + ".code.f32");
  }
  delete train;
  delete test;
  return 0;
}
