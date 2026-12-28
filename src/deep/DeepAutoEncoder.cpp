/*****************************************************************************
 
 Copyright (c) 2008-2011, Sascha Lange, 
 All rights reserved.
 
 Redistribution and use in source and binary forms, with or without 
 modification, are permitted provided that the following conditions are met:
 
 - Redistributions of source code must retain the above copyright notice, this
 list of conditions and the following disclaimer.
 
 - Redistributions in binary form must reproduce the above copyright notice,
 this list of conditions and the following disclaimer in the documentation
 and/or other materials provided with the distribution.
 
 - Neither the name of Sascha Lange Software nor the names of its 
 contributors may be used to endorse or promote products derived from this
 software without specific prior written permission.
 
 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
 ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR 
 CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF 
 SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS 
 INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN 
 CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) 
 ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE 
 POSSIBILITY OF SUCH DAMAGE.
 
 ****************************************************************************/


/*  DeepAutoEncoder.cpp
 *  Created by Sascha Lange on 03.10.08.
 */

#include "BasicLayerTypes.h"
#include "DeepAutoEncoder.h"
#include "npp2.h"
#include "PatternSet.h"
#include <exception>
#include <map>
#include <cassert>
#include <fstream>

using namespace std;
using namespace NPP2;


DeepAutoEncoder::DeepAutoEncoder(Net* net, bool own) : own(own)
{
  fullNet = net;
}


DeepAutoEncoder::~DeepAutoEncoder()
{
  if (own) delete fullNet;
}

void DeepAutoEncoder::pretrain(const PatternSet& patterns, const std::vector<CascadeParams>& params)
{
  pretrain(patterns, 1, params);
}


// training procedure that does not change the original net's structure
void DeepAutoEncoder::pretrain(const PatternSet& patterns, int numMiniBatches, const std::vector<CascadeParams>& params)
{  
  int numCascades = (fullNet->topoData.layerCount-1) / 2;  // determins the number of layer-wise pretraining procedures (cascades) to pretrain each layer. e.g. for a 3-layer network only one cascade
  
  
  // now create a pattern set with lists appropriate for holding the 
  // "local" training pattern (that are the activations of the previous layer)
  PatternSet localPattern; 
  
  localPattern.pattern_count = patterns.pattern_count;
  localPattern.input = new FTYPE*[patterns.pattern_count]; // we only need input 
  localPattern.input_count = patterns.input_count; 
  
  for (int i=0; i < patterns.pattern_count; i++) {
    localPattern.input[i] = new FTYPE[patterns.input_count]; // matches input layer
    for (int j=0; j < patterns.input_count; j++) {
      localPattern.input[i][j] = patterns.input[i][j];
    }
  }
  
  char buf[1024]; // buffer for creating filenames
  
  for (int c=0; c < numCascades; c++) { // works from outermost to innermost layer
    cout << "Starting cascade " << c << endl << flush;
    
    Net net;     // create new shallow autoencoder

    vector<LayerArguments*> netSpecification;
    netSpecification.push_back(fullNet->layers[c]->getArguments());  // layer in encoder part
    netSpecification.push_back(fullNet->layers[c+1]->getArguments());// subsequent layer will become the "code - layer"
    netSpecification.push_back(fullNet->layers[fullNet->topoData.layerCount-1-c]->getArguments()); // layer in decoder part corresponding to layer from encoder part

    net.createLayers(netSpecification, fullNet->numCopies, true);   // create layers of specified sizes
    
    net.layers[1]->copyWeights(fullNet->layers[c+1]);   // this call is not necessary for fully connected layers (will call initWeights in a second), but perhaps for other types such as IndividuallyConnectedLayers.
    net.layers[2]->copyWeights(fullNet->layers[fullNet->topoData.layerCount-1-c]); 

    
    FTYPE uparams[MAX_PARAMS] = { // either use parameters as specified or standard values (if no parameters specified for this cascade
      (int)params.size() > c ? (params[c].deltaStart > 0. ? params[c].deltaStart : params[c].deltaMax / 10.) : 0.01, 
      (int)params.size() > c ? params[c].deltaMax : .1, 
      (int)params.size() > c ? params[c].decay > 0. ? params[c].decay : params[c].deltaMax / 100. : .001,  0., 0., 0., 0., 0., 0., 0.};
    net.setUpdateFunc(0, uparams);  // RPROP
    
    // the two layers are trained as what they are in the autoencoder: with
    // their activation functions. Trained as logistic units, whatever they
    // are, their weights are of no use to an autoencoder of other units.
    const int encoderAct = fullNet->layers[c+1]->actId;
    const int decoderAct = fullNet->layers[fullNet->topoData.layerCount-1-c]->actId;
    net.setLayerActivationFunction(1, encoderAct);
    net.setLayerActivationFunction(2, decoderAct);
    if (encoderAct == NPP_LOGISTIC && decoderAct == NPP_LOGISTIC) {
      net.initWeights(0,.5); // 1. / net.layers[0]->numUnits);
    }
    else { // weights from -0.5 to 0.5 are too large for units that do not saturate
      net.initWeights(NPP_GLOROT);
    }

    
    assert(net.layers[0]->numUnits   == fullNet->layers[c]->numUnits);
    assert(net.layers[1]->numWeights == fullNet->layers[c+1]->numWeights);
    assert(net.layers[2]->numWeights == fullNet->layers[fullNet->topoData.layerCount-1-c]->numWeights);

    sprintf(buf, "pretrain_%d_init.net", c);
    net.saveNet(buf);   // save network, mainly for debugging purposes
    
    // //////////////// actual training of subnet //////////////////////
    double tss=0.;
    int epochs = (int)params.size() > c ? params[c].epochs : 50;
    assert (net.topoData.inCount == localPattern.input_count);
    assert (net.topoData.outCount == localPattern.input_count);

    for (int epoch=0; epoch < epochs; epoch++) {
      tss = net.train(&localPattern, net.numCopies, true, squaredError(), numMiniBatches);       // train for one epoch using as many threads as possible
      if (epoch % ((epochs / 10) < 1 ? 1 : epochs / 10) == 0) {
        cout << "Epoch " << epoch << " ss: " << (tss/patterns.pattern_count) << endl << flush;
      }
      if ((tss/ (localPattern.pattern_count)) < 0.01) { break; } // "early" stopping when finished training
    }
    cout << "Cascade " << c << " FINAL_TSS: " << tss << endl;
    sprintf(buf, "pretrain_%d_trained.net", c);
    net.saveNet(buf);
    // /////////////////////////////////////////////////////////////////
    
    
    // net.clearDerivatives();
    int newSize = net.layers[1]->numUnits;
    for (int p=0; p < localPattern.pattern_count; p++) { // propagte every pattern through the network and create a new training pattern for the next layer by storing activations of the inner hidden layer. The next inner layers will be trained on reproducing these exact activations. 
      net.forwardPass(localPattern.input[p], net.outVec);
      delete [] localPattern.input[p];   // delete old input pattern
      localPattern.input[p] = new FTYPE[newSize]; // create new with appropriate size
      for (int neuron=0; neuron < newSize; neuron++) {
        assert(net.layers[1]->out[0] == 1.);
        localPattern.input[p][neuron] = net.layers[1]->out[neuron+1];
      }
    }
    localPattern.input_count = newSize;
    
    // now copy back the pre-trained weights to the appropriate places
    fullNet->layers[c+1]->copyWeights(net.layers[1]); 
    fullNet->layers[fullNet->topoData.layerCount-1-c]->copyWeights(net.layers[2]);    
  }
}



// for each layer of the autoencoder of the given stage the number of the 
// layer of the full autoencoder it is a copy of: the encoder up to the 
// stage's code layer, then the decoder from that layer's counterpart on
static vector<int> stageLayers(int stage, int layerCount)
{
  vector<int> origin;
  for (int i=0; i <= stage+1; i++) {
    origin.push_back(i);
  }
  for (int i=layerCount-1-stage; i < layerCount; i++) {
    origin.push_back(i);
  }
  return origin;
}

// mean squared error per output unit of reproducing the patterns
static double reconstructionError(Net* net, const PatternSet& patterns, int threads)
{
  Error error = net->test(&patterns, threads, true);
  return error.regrError / ((double)patterns.pattern_count * net->getTopologyData().outCount);
}

int DeepAutoEncoder::getStageCount() const
{
  return (fullNet->topoData.layerCount-1) / 2;
}

Net* DeepAutoEncoder::deriveStageNet(int stage) const
{
  assert(stage >= 0 && stage < getStageCount());
  const vector<int> origin = stageLayers(stage, fullNet->topoData.layerCount);
  
  vector<LayerArguments*> netSpecification;
  for (unsigned int i=0; i < origin.size(); i++) {
    // a layer can only be put behind another one than in the full net, if that one has as many units
    if (i > 0 && fullNet->layers[origin[i]-1]->numUnits != fullNet->layers[origin[i-1]]->numUnits) {
      cerr << "Layer " << origin[i] << " expects " << fullNet->layers[origin[i]-1]->numUnits << " units before it, but layer " 
           << origin[i-1] << " has " << fullNet->layers[origin[i-1]]->numUnits << ": the layers of the autoencoder do not mirror each other." << endl;
      exit(1);
    }
    netSpecification.push_back(fullNet->layers[origin[i]]->getArguments());
  }
  Net* net = new Net();
  net->batchRows = fullNet->batchRows;             // before the layers are created: they take their size from it
  net->threadedUpdate = fullNet->threadedUpdate;
  net->skipInputDerivative = fullNet->skipInputDerivative;
  net->createLayers(netSpecification, fullNet->numCopies, true);
  
  for (unsigned int i=1; i < origin.size(); i++) {
    assert(net->layers[i]->numUnits == fullNet->layers[origin[i]]->numUnits);
    net->setLayerActivationFunction(i, fullNet->layers[origin[i]]->actId); // the arguments of a layer do not hold it
    net->layers[i]->copyWeights(fullNet->layers[origin[i]]);
  }
  if (fullNet->updateFunction) {
    net->setUpdateFunc(fullNet->updateType, fullNet->updateParams);
  }
  else { // a net that was never given an update function: RProp with the standard values of pretrain
    FTYPE uparams[MAX_PARAMS] = { 0.01, .1, .001, 0., 0., 0., 0., 0., 0., 0. };
    net->setUpdateFunc(NPP_RPROP, uparams);
  }
  return net;
}

// training from the outside in: every stage trains the autoencoder of the
// layers trained so far and one new pair of layers in its middle on the 
// patterns themselves, and copies all its weights back to the full autoencoder.
vector<StageResult> DeepAutoEncoder::incrementalTrain(const PatternSet& patterns, const vector<StageParams>& params, const PatternSet* testPatterns, ostream& out, int numMiniBatches, const StageObserver& observer, int firstStage, const EpochObserver& epochObserver)
{
  vector<StageResult> results;
  const int numStages = getStageCount();
  assert(firstStage >= 0 && firstStage < numStages);
  const double outputs = (double)patterns.pattern_count * fullNet->topoData.outCount;
  
  for (int stage=firstStage; stage < numStages; stage++) { // works from outermost to innermost layers
    const StageParams stageParams = (int)params.size() > stage ? params[stage] : StageParams();
    const vector<int> origin = stageLayers(stage, fullNet->topoData.layerCount);
    const int layerCount = origin.size();
    const int newEncoder = stage+1, newDecoder = stage+2; // the two layers that are new in this stage
    
    Net* net = deriveStageNet(stage); // the layers of earlier stages come trained, the new ones as the full net holds them
    const int threads = net->numCopies;
    
    // the update function of the stage with another first parameter (learning rate or first step)
    FTYPE rated[MAX_PARAMS];
    for (int i=0; i < MAX_PARAMS; i++) {
      rated[i] = net->updateParams[i];
    }
    const FTYPE ownRate = rated[0];
    const FTYPE warmupRate = stageParams.warmupRate > 0 ? stageParams.warmupRate : ownRate;
    const FTYPE rate = stageParams.rate > 0 ? stageParams.rate : ownRate;
    
    StageResult result;
    result.stage = stage;
    result.layerCount = layerCount;
    result.mseStart = reconstructionError(net, patterns, threads);
    int epochOfStage = 0;
    
    // warm-up: the layers of the earlier stages are held, so that the 
    // derivatives that come through the untrained layers do not change them
    const bool warmup = stage > 0 && stageParams.warmupEpochs > 0;
    if (warmup) {
      if (warmupRate != ownRate) {
        rated[0] = warmupRate;
        net->setUpdateFunc(net->updateType, rated);
      }
      HOLD hold;
      for (int i=1; i < layerCount; i++) {
        if (i != newEncoder && i != newDecoder) {
          net->layers[i]->setUpdateFunction(&hold);
        }
      }
      for (int epoch=0; epoch < stageParams.warmupEpochs; epoch++, epochOfStage++) {
        double tss = net->train(&patterns, threads, true, squaredError(), numMiniBatches);
        if (epochObserver) {
          epochObserver(stage, epochOfStage, true, tss / outputs, *net);
        }
      }
      if (rate == warmupRate) {
        for (int i=1; i < layerCount; i++) { // let them learn again; the new layers keep what their update function has adapted
          if (i != newEncoder && i != newDecoder) {
            net->layers[i]->setUpdateFunction(net->updateFunction);
          }
        }
      }
    }
    if (rate != (warmup ? warmupRate : ownRate)) { // all layers start anew with the rate of this part
      rated[0] = rate;
      net->setUpdateFunc(net->updateType, rated);
    }
    result.mseWarmup = reconstructionError(net, patterns, threads);
    
    // now all layers of the stage learn; in the first stage that includes the warm-up epochs
    const int epochs = stageParams.epochs + (stage == 0 ? stageParams.warmupEpochs : 0);
    for (int epoch=0; epoch < epochs; epoch++, epochOfStage++) {
      double tss = net->train(&patterns, threads, true, squaredError(), numMiniBatches);
      if (epochObserver) {
        epochObserver(stage, epochOfStage, false, tss / outputs, *net);
      }
    }
    result.mseEnd = reconstructionError(net, patterns, threads);
    result.mseTest = testPatterns ? reconstructionError(net, *testPatterns, threads) : -1.;
    
    for (int i=1; i < layerCount; i++) { // copy all weights back: the layers of earlier stages have changed as well
      fullNet->layers[origin[i]]->copyWeights(net->layers[i]);
    }
    
    out << "Stage " << stage << " of " << numStages << " (" << layerCount << " layers, code of " 
        << net->layers[newEncoder]->numUnits << " units): MSE " << result.mseStart << " at the start, ";
    if (stage > 0) {
      out << result.mseWarmup << " after " << stageParams.warmupEpochs << " epochs of warm-up, ";
    }
    out << result.mseEnd << " after " << epochs << " epochs of all layers";
    if (testPatterns) {
      out << ", " << result.mseTest << " on the test patterns";
    }
    out << endl << flush;
    
    results.push_back(result);
    if (observer) {
      observer(stage, *net);
    }
    delete net;
  }
  return results;
}

  
double DeepAutoEncoder::train(const PatternSet& pattern, int numEpochs, ostream& out, const PatternSet* testPattern, int offset, int numBatches)
{
  double tss = 0.0;
  if (numEpochs == 0) {
    numEpochs = 1; ///< \todo : in this case train until error is "very small"
  }
  //fullNet->clear_derivatives();
    
  for (int epoch=0; epoch < numEpochs; epoch++) {
    
    if (testPattern && epoch % 10 == 0) {
      Error testerr = fullNet->test(testPattern, fullNet->numCopies, true);
      out << "MSE_TEST in epoch " << epoch + offset << ": " << testerr.regrError / (testPattern->pattern_count * fullNet->topoData.outCount) << endl;
    }
    
    tss = fullNet->train(&pattern, fullNet->numCopies, true,  squaredError(), numBatches);
    out << "MSE in epoch " << epoch + offset << ": " << tss / (pattern.pattern_count * fullNet->topoData.outCount) << endl; 
  }
  return tss;
}


Net* DeepAutoEncoder::deriveEncoderNet() const 
{ 
  vector<LayerArguments*> netSpecification;
  int numLayers = (fullNet->topoData.layerCount+1) / 2;
  
  for (int i=0; i < numLayers; i++) {
    netSpecification.push_back(fullNet->layers[i]->getArguments());
  }
 
  Net* net = new Net();
  net->createLayers(netSpecification, fullNet->numCopies, true);  
  
  for (int i=1; i < net->topoData.layerCount; i++) {
    net->layers[i]->copyWeights(fullNet->layers[i]);  
  }

  net->setUpdateFunc(0, fullNet->updateParams);  // TODO
  
  return net;
}
  



