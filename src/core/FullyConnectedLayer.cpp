/*****************************************************************************
 
 Copyright (c) 2009-2011, Sascha Lange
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

/*
 *  Part of LayerTypes.cpp
 *  that was created by Sascha Lange on 30.04.09.
 */


#include "FullyConnectedLayer.h"
#include "npp2.h"
#include <cstdlib>
#include <iostream>
#include <functions.h>
#include "PatternSet.h"

#if  (defined(__APPLE_CPP__) || defined(__APPLE_CC__) || defined(__MACOS_CLASSIC__))
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

#include "Registry.h"
#include <cassert>
#include <thread>
#include <vector>

using namespace std;
using namespace NPP2;


FullyConnectedLayer::FullyConnectedLayerArguments::FullyConnectedLayerArguments( int numUnits)
: BasicLayerArguments(numUnits, 1)
{ identifer = "FullyConnectedLayer"; }

FullyConnectedLayer::FullyConnectedLayerArguments::FullyConnectedLayerArguments( int numCols, int numRows)
: BasicLayerArguments(numCols, numRows)
{ identifer = "FullyConnectedLayer"; }


FullyConnectedLayer::FullyConnectedLayer(Net* net, int layerId, int firstUnitId, int unitsPerRow, int numRows, int numCopies)
: BasicLayerType(net, layerId, firstUnitId, unitsPerRow, numRows, numCopies), weights(0), variables(0), previousDim(0)
{
  identifer = "FullyConnectedLayer";
}

FullyConnectedLayer::FullyConnectedLayer() 
: BasicLayerType(0, 0, 0, 0, 0, 0), weights(0), dEdw(0), delta(0), variables(0), previousDim(0) 
{
  identifer = "FullyConnectedLayer";
}

FullyConnectedLayer::FullyConnectedLayer(Net* net, int layerId, const LayerArguments* args)
: BasicLayerType(net, layerId, args), weights(0), variables(0), previousDim(0)
{
  identifer = "FullyConnectedLayer";
}


LayerArguments* FullyConnectedLayer::getArguments() const
{
  return new FullyConnectedLayerArguments( numCols, numRows );
}

FullyConnectedLayer::~FullyConnectedLayer() 
{
  if (weights) {
    delete [] weights;
    delete [] dEdw;
    delete [] delta;
  }
  if (variables) {
    delete [] variables;
  }
  if (updateFunction) {
    delete updateFunction;
  }
}

void FullyConnectedLayer::connectLayer(const BasicLayerType* previousLayer)
{
  this->previousDim = previousLayer->numUnits;
  this->numWeights = (previousDim+1) * numUnits;
  
  weights = new FTYPE[(previousDim+1) * numUnits];
  delta = new FTYPE[(previousDim+1) * numUnits];
  dEdw = new FTYPE[(previousDim+1) * numUnits * (numCopies+1)];  // n-copies, used by the n-threads to accumulate deriv. for patterns
  
  memset(delta, 0, sizeof(FTYPE) * (previousDim+1)*numUnits);
  memset(dEdw, 0, sizeof(FTYPE) * (previousDim+1)*numUnits*(numCopies+1));
  
  if (updateFunction) {
    setUpdateFunction(updateFunction);  // re-set the updateFunction in order to create and initialize the variable-vector
  }
}

void FullyConnectedLayer::setUpdateFunction(const UpdateFunction* updateFunction)
{
  const UpdateFunction* oldf = this->updateFunction;
  this->updateFunction = updateFunction->clone();
  
  if (oldf) {
    delete oldf;
  }
  
  if (weights) {
    if (variables) {
      delete [] variables;
    }
    int numVariables = this->updateFunction->getNumVariables();
    variables = new FTYPE[(previousDim+1) * numUnits * numVariables];
    for (int i=0; i < (previousDim+1) * numUnits; i++) {
      this->updateFunction->initVariables(&variables[i*numVariables]);
    }
  }
}



void FullyConnectedLayer::initWeights(int mode, FTYPE range)
{
  if(mode == 0){
    for(int i=0; i < numWeights; i++) {
      weights[i] = (FTYPE)((2.0 * range * drand48()) -range);
    }
  }
  else if(mode == NPP_GLOROT){ // after Glorot and Bengio: the range shrinks with the sizes of both layers, all biases = 0.0
    double limit = sqrt(6. / (previousDim + numUnits));
    for (int to=0; to < numUnits; to++) {
      weights[(previousDim+1)*to] = (FTYPE) 0;
      for (int from=1; from < previousDim+1; from++) {
        weights[(previousDim+1)*to+from] = (FTYPE)((2.0 * limit * drand48()) -limit);
      }
    }
  }
  else if(mode == 1){ /* all biases = 0.0 */
    /*
     for(i=topo_data.in_count+1;i<=topo_data.unit_count;i++){ 
     if((wptr=unit[i].weights)!=NULL){
     wptr->value = (FTYPE) 0;
     wptr=wptr->next;
     for (; wptr!=NULL; wptr=wptr->next)
     wptr->value = (FTYPE)((2.0 * range * drand48()) -range);
     }
     }
     */
  }
}

void FullyConnectedLayer::forwardPass(FTYPE *input, int copy, int rows)
{
  netInputs(input, copy, rows);
  int pos = copyPos(copy);
  for (int r=0; r < rows; r++, pos += numUnits+1) {
    activate(&netin[pos+1], &out[pos+1], numUnits);
  }
}

// the net inputs of all units for the given number of patterns: one matrix
// product. Also used by layers that only differ in their activation.
void FullyConnectedLayer::netInputs(FTYPE *input, int copy, int rows)
{
  int pos = copyPos(copy);
  if (rows == 1) {
    CBLAS(gemv) (CblasRowMajor, CblasNoTrans, numUnits, previousDim+1,    // M = Ausgabevektor mit netins. N = Eingabevektor mit Ausgabe der vorherigen Schicht (+1 Bias-Neuron)
                 1., weights, previousDim+1, input, 1, 0., &netin[pos+1], 1); // lda ist bei row-major die Spaltenanzahl previousDim+1
  }
  else {
    CBLAS(gemm) (CblasRowMajor, CblasNoTrans, CblasTrans, rows, numUnits, previousDim+1,       // netin = input * weights^T: a row of netins per pattern. input has the outputs of the previous layer (+1 Bias-Neuron) in its rows
                 1., input, previousDim+1, weights, previousDim+1, 0., &netin[pos+1], numUnits+1); // +1 skips the bias column of netin
  }
}

void FullyConnectedLayer::backwardPass(FTYPE *dedout, int copy, int rows)
{
  int pos = copyPos(copy);
  for (int r=0, p=pos; r < rows; r++, p += numUnits+1) {
    derive(&dEdo[p+1], &out[p+1], &netin[p+1], &dEdnet[p+1], numUnits);
    if (getLayerType() == INPUT_LAYER && dedout) {
      memcpy(dedout + r*(numUnits+1), &(dEdnet[p+1]), sizeof (FTYPE) * numUnits);
    }
  }
  if (getLayerType() == INPUT_LAYER) {
    return; // ready. Otherwise calc derivs for weights and output of previous layer.
  }
  backwardProducts(dedout, copy, rows);
}

// given dEdnet of the given number of patterns: sums the derivatives for the
// weights and calculates those for the outputs of the previous layer.
void FullyConnectedLayer::backwardProducts(FTYPE *dedout, int copy, int rows)
{
  int pos = copyPos(copy);
  int posWeightMatrices = copy*(previousDim+1) * numUnits; // this points to the correct copy of the weights matrices and the corresponding derivatives
  FTYPE* previousOut = &net->layers[layerId-1]->out[net->layers[layerId-1]->copyPos(copy)];
  if (rows == 1) {
    CBLAS(gemm)(CblasRowMajor, CblasNoTrans, CblasNoTrans, numUnits, previousDim+1, 1, 1., &dEdnet[pos+1], 1, 
                previousOut, previousDim+1, 1.,  // -> 1 in order to sum up over the patterns!
                &dEdw[posWeightMatrices], previousDim+1); // sum up in correct copy of dEdw
  
    if (dedout) CBLAS(gemv)(CblasRowMajor, CblasTrans, numUnits, previousDim, 1., weights+1, previousDim+1, &dEdnet[pos+1], 1, 0., dedout, 1);  // skip bias
  }
  else {
    CBLAS(gemm)(CblasRowMajor, CblasTrans, CblasNoTrans, numUnits, previousDim+1, rows, 1., &dEdnet[pos+1], numUnits+1,  // dEdw += dEdnet^T * out of previous layer
                previousOut, previousDim+1, 1.,  // -> 1 in order to sum up over the patterns!
                &dEdw[posWeightMatrices], previousDim+1); // sum up in correct copy of dEdw
  
    if (dedout) CBLAS(gemm)(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, previousDim, numUnits, 1., &dEdnet[pos+1], numUnits+1,  // dedout = dEdnet * weights
                            weights+1, previousDim+1, 0., dedout, previousDim+1);  // skip bias
  }
}

void FullyConnectedLayer::updateWeights(int numThreads)
{
  if (!updateFunction || !weights || !variables) {
    cerr << "Layer " << layerId << " not correctly initialized." << endl;
    exit(1);
  }
  
  if (numThreads > 1 && net->threadedUpdate) { // each thread sums the derivatives and updates the weights of its share of the units
    vector<thread> threads;
    for (int i=0; i < numThreads; i++) {
      threads.emplace_back(&FullyConnectedLayer::updateUnits, this, (long)numUnits*i/numThreads, (long)numUnits*(i+1)/numThreads, numThreads);
    }
    for (int i=0; i < numThreads; i++) {
      threads[i].join();
    }
    return;
  }
  
  if (numThreads > 1) {
    for (int i=1; i <= numThreads; i++) {
      CBLAS(axpy)((previousDim+1)*numUnits, 1., &dEdw[(previousDim+1)*numUnits*i], 1, dEdw, 1); // sum the partial sums of the derivatives
      CBLAS(scal)((previousDim+1)*numUnits, 0., &dEdw[(previousDim+1)*numUnits*i], 1);          // and set the copies back to zero (for the next iteration)
    }
  }
  
  int numVariables = updateFunction->getNumVariables();
  for (int to=0; to < numUnits; to++) {
    for (int from=0; from < previousDim+1; from++) {
      int pos = (previousDim+1)*to+from;
      //double save = weights[pos];
      (*updateFunction) (&weights[pos], &delta[pos], &dEdw[pos], &variables[pos*numVariables]); // now calculte the weight change and apply it
    }
  }  
}


// the update of the weights to the units from first up to (not including) end,
// summed over the given number of copies. Used by the threads of updateWeights.
void FullyConnectedLayer::updateUnits(int first, int end, int numThreads)
{
  int numVariables = updateFunction->getNumVariables();
  int begin = (previousDim+1)*first, count = (previousDim+1)*(end-first);
  
  for (int i=1; i <= numThreads; i++) {
    CBLAS(axpy)(count, 1., &dEdw[(previousDim+1)*numUnits*i + begin], 1, &dEdw[begin], 1); // sum the partial sums of the derivatives
    CBLAS(scal)(count, 0., &dEdw[(previousDim+1)*numUnits*i + begin], 1);                  // and set the copies back to zero (for the next iteration)
  }
  for (int pos=begin; pos < begin+count; pos++) {
    (*updateFunction) (&weights[pos], &delta[pos], &dEdw[pos], &variables[pos*numVariables]); // now calculte the weight change and apply it
  }
}

void FullyConnectedLayer::copyWeights(const BasicLayerType* layer)
{
  const FullyConnectedLayer* flayer;
  try {
    flayer = dynamic_cast<const FullyConnectedLayer*> (layer);
  } catch (exception& e) {
    cerr << "Tried to copy weights from a layer of a different type." << endl;
    exit(1);
  }
  if (!weights) {
    connectLayer(net->layers[layerId-1]);
  }
  if (flayer->numUnits != numUnits) {
    cerr << "The target layer has not as many neurons as the source layer." << endl;
    exit(1);
  }
  if (flayer->previousDim != previousDim) {
    cerr << "The target's layer previous layer has not as many neurons as the source layer's previous layer." << endl;
    exit(1);
  }
  assert (numWeights == flayer->numWeights);
  
  memcpy(weights, flayer->weights, flayer->numWeights*sizeof(FTYPE));
}


// input and output

void BasicLayerType::writeToStream(std::ostream& out) const
{
  out << layerId << " " << identifer << endl << numUnits << " " << firstUnitId << " " << (firstUnitId+numUnits-1) << endl;
  out << numRows << " " << numCols << " " << numCopies << endl;
  out << actId << " " << endl;
}

void BasicLayerType::readFromStream(std::istream& in)
{
  int lastUnitId;
  in >> numUnits >> firstUnitId >> lastUnitId;
  assert(lastUnitId == firstUnitId + numUnits-1);
  in >> numRows >> numCols >> numCopies >> actId;
  assert (numRows*numCols == numUnits);
  
  BasicLayerType::initLayer();
}

void FullyConnectedLayer::writeToStream(std::ostream& out) const
{
  BasicLayerType::writeToStream(out);
  
  if (getLayerType() == INPUT_LAYER) return; // no weights in input layer.
  
  int size = (previousDim+1) * numUnits;
  out << previousDim << " " << numUnits << " " << size << endl;
  for (int i=0; i < numUnits; i++) {
    for (int j=0; j < (previousDim+1); j++) { // inklusive Biasneuron (ID: 0)
      out << weights[i*(previousDim+1) + j] << " ";
    }
    out << endl;
  }
}

void FullyConnectedLayer::readFromStream(std::istream& in)
{
  BasicLayerType::readFromStream(in);
  
  if (getLayerType() == INPUT_LAYER) return;
  
  int size;
  in >> previousDim >> numUnits >> size;
  assert ((previousDim+1) * numUnits == size);
  
  connectLayer(net->layers[layerId-1]);
  
  for (int i=0; i < numUnits; i++) {
    for (int j=0; j < (previousDim+1); j++) {
      in >> weights[i*(previousDim+1) +j];
    }
  }
}

REGISTER_LAYERTYPE(FullyConnectedLayer, "Standard layer type where each neuron is connected to all neurons of the preceeding layer.")




