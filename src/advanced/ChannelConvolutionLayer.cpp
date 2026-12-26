/*****************************************************************************

 Copyright (c) 2009-2026, Sascha Lange,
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

/*  ChannelConvolutionLayer.cpp
 *  A convolution layer with channels, added in 2026.
 */

#include "ChannelConvolutionLayer.h"
#include "npp2.h"
#include "LayerRegistry.h"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

#if  (defined(__APPLE_CPP__) || defined(__APPLE_CC__) || defined(__MACOS_CLASSIC__))
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

using namespace NPP2;
using namespace std;

// NPP_AUTO: from this number of weights per kernel on (maps of the wide side
// times kernelSize^2), and with at least this many maps on the narrow side,
// the matrix product is used instead of the loops. Measured on an AMD EPYC
// 9B45 with OpenBLAS 0.3.20: there the matrix product is 1.2 to 5.6 times
// faster from these sizes on, and up to 4 times slower below them. With the
// reference BLAS the loops are always as fast or faster: build with
// -DNPP2_AUTO_MATRIX=OFF then, and NPP_AUTO always takes the loops.
static const int MATRIX_FROM_KERNEL_WEIGHTS = 32;
static const int MATRIX_FROM_MAPS = 8;
#ifdef NPP2_AUTO_LOOPS
static const bool AUTO_MAY_USE_MATRIX = false;
#else
static const bool AUTO_MAY_USE_MATRIX = true;
#endif

#define NPP2_RESTRICT __restrict__


ChannelConvolutionLayer::ChannelConvolutionLayerArguments::ChannelConvolutionLayerArguments(int channels, int kernelSize, int stepsize, int inputChannels, bool shareBias, int product)
: BasicLayerArguments(0, 0), channels(channels), kernelSize(kernelSize), stepsize(stepsize), inputChannels(inputChannels), transposed(false), shareBias(shareBias), product(product)
{ identifer = "ChannelConvolutionLayer"; }

ChannelConvolutionLayer::ChannelConvolutionLayerArguments::ChannelConvolutionLayerArguments(int mapCols, int mapRows, int channels, int kernelSize, int stepsize, int inputChannels, bool transposed, bool shareBias, int product)
: BasicLayerArguments(mapCols, mapRows * channels), channels(channels), kernelSize(kernelSize), stepsize(stepsize), inputChannels(inputChannels), transposed(transposed), shareBias(shareBias), product(product)
{ identifer = "ChannelConvolutionLayer"; }


ChannelConvolutionLayer::ChannelConvolutionLayer()
: BasicLayerType(0, 0, 0, 0, 0, 0), channels(1), mapRows(0), kernelSize(1), stepsize(1), inputChannels(1), transposed(false), shareBias(true), product(NPP_AUTO), useMatrix(false), numBiases(0)
{
  identifer = "ChannelConvolutionLayer";
}

ChannelConvolutionLayer::ChannelConvolutionLayer(Net* net, int layerId, const LayerArguments* args)
: BasicLayerType(net, layerId, args), useMatrix(false), numBiases(0)
{
  identifer = "ChannelConvolutionLayer";
  const ChannelConvolutionLayerArguments* cargs = dynamic_cast<const ChannelConvolutionLayerArguments*> (args);
  if (!cargs) {
    cerr << "A ChannelConvolutionLayer needs ChannelConvolutionLayerArguments." << endl;
    exit(1);
  }
  setUp(cargs);
}

ChannelConvolutionLayer::~ChannelConvolutionLayer()
{
  if (updateFunction) {
    delete updateFunction;
  }
}

void ChannelConvolutionLayer::setUp(const ChannelConvolutionLayerArguments* args)
{
  channels = args->channels;
  kernelSize = args->kernelSize;
  stepsize = args->stepsize;
  inputChannels = args->inputChannels;
  transposed = args->transposed;
  shareBias = args->shareBias;
  product = args->product;
  if (channels < 1 || inputChannels < 1 || kernelSize < 1 || stepsize < 1) {
    cerr << "ERROR: A ChannelConvolutionLayer needs at least one map on both sides, and a kernel and a step of at least 1." << endl;
    exit(1);
  }
  if (numUnits == 0) { // the size follows from the previous layer
    if (transposed) {
      cerr << "ERROR: A transposed ChannelConvolutionLayer needs the size of its maps." << endl;
      exit(1);
    }
    if (layerId == 0 || !net->layers[layerId-1]) {
      cerr << "ERROR: Construct the previous layer and add it to the net before a ChannelConvolutionLayer without a size, or give its size." << endl;
      exit(1);
    }
    const BasicLayerType* previous = net->layers[layerId-1];
    if (previous->numRows % inputChannels != 0) {
      cerr << "ERROR: The " << previous->numRows << " rows of the previous layer are not " << inputChannels << " maps of the same size." << endl;
      exit(1);
    }
    int previousRows = previous->numRows / inputChannels;
    if (kernelSize > previousRows || kernelSize > previous->numCols) {
      cerr << "ERROR: Kernel at least in one dimension is bigger than the maps of the previous layer." << endl;
      exit(1);
    }
    numCols = (previous->numCols - kernelSize) / stepsize + 1;
    mapRows = (previousRows - kernelSize) / stepsize + 1;
    numRows = mapRows * channels;
    numUnits = numCols * numRows;
    initLayer();
  }
  else {
    mapRows = numRows / channels;
  }
}

FTYPE& ChannelConvolutionLayer::kernelWeight(int narrowMap, int wideMap, int ky, int kx)
{
  return weights[numBiases + ((narrowMap * geometry.wideChannels + wideMap) * kernelSize + ky) * kernelSize + kx];
}

FTYPE& ChannelConvolutionLayer::bias(int unit)
{
  return weights[shareBias ? unit / (mapRows * numCols) : unit];
}

LayerArguments* ChannelConvolutionLayer::getArguments() const
{
  return new ChannelConvolutionLayerArguments(numCols, mapRows, channels, kernelSize, stepsize, inputChannels, transposed, shareBias, product);
}


#ifdef __APPLE__
#pragma mark -
#pragma mark Connecting
#endif

void ChannelConvolutionLayer::connectLayer(const BasicLayerType* previous)
{
  assert(net && layerId > 0 && previous);
  if (previous->numRows % inputChannels != 0) {
    cerr << "ERROR: The " << previous->numRows << " rows of the previous layer are not " << inputChannels << " maps of the same size." << endl;
    exit(1);
  }
  int previousRows = previous->numRows / inputChannels;
  geometry.kernel = kernelSize;
  geometry.step = stepsize;
  if (!transposed) {
    geometry.wideCols = previous->numCols;   geometry.wideRows = previousRows;  geometry.wideChannels = inputChannels;
    geometry.narrowCols = numCols;           geometry.narrowRows = mapRows;     geometry.narrowChannels = channels;
    if (kernelSize > geometry.wideCols || kernelSize > geometry.wideRows ||
        numCols != (geometry.wideCols - kernelSize) / stepsize + 1 || mapRows != (geometry.wideRows - kernelSize) / stepsize + 1) {
      cerr << "ERROR: Maps of " << numCols << " x " << mapRows << " do not follow from maps of " << geometry.wideCols << " x " << geometry.wideRows
           << " with a kernel of " << kernelSize << " and a step of " << stepsize << "." << endl;
      exit(1);
    }
  }
  else {
    geometry.wideCols = numCols;             geometry.wideRows = mapRows;       geometry.wideChannels = channels;
    geometry.narrowCols = previous->numCols; geometry.narrowRows = previousRows; geometry.narrowChannels = inputChannels;
    if ((geometry.narrowCols - 1) * stepsize + kernelSize > numCols || (geometry.narrowRows - 1) * stepsize + kernelSize > mapRows) {
      cerr << "ERROR: Transposed maps of " << numCols << " x " << mapRows << " are too small for maps of " << geometry.narrowCols << " x " << geometry.narrowRows
           << " with a kernel of " << kernelSize << " and a step of " << stepsize << "." << endl;
      exit(1);
    }
  }

  numBiases = shareBias ? channels : numUnits;
  numWeights = numBiases + geometry.narrowChannels * geometry.kernelWeights();
  if ((int)weights.size() != numWeights) {  // otherwise they were read or copied before
    weights.assign(numWeights, 0.);
  }
  delta.assign(numWeights, 0.);
  dEdw.assign((size_t)numWeights * (numCopies+1), 0.);  // n-copies, used by the n-threads to accumulate deriv. for patterns

  useMatrix = product == NPP_MATRIX ||
              (product == NPP_AUTO && AUTO_MAY_USE_MATRIX && 
               geometry.kernelWeights() >= MATRIX_FROM_KERNEL_WEIGHTS && geometry.narrowChannels >= MATRIX_FROM_MAPS);
  if (useMatrix) {
    unfolded.assign((size_t)geometry.kernelWeights() * geometry.places() * (numCopies+1), 0.);
  }
  else {
    unfolded.clear();
  }

  if (updateFunction) {
    setUpdateFunction(updateFunction);  // re-set the updateFunction in order to create and initialize the variable-vector
  }
}

void ChannelConvolutionLayer::setUpdateFunction(const UpdateFunction* updateFunction)
{
  const UpdateFunction* oldf = this->updateFunction;
  this->updateFunction = updateFunction->clone();
  if (oldf) {
    delete oldf;
  }
  if (weights.size()) {
    int numVariables = this->updateFunction->getNumVariables();
    variables.resize(weights.size() * numVariables);
    for (unsigned int i=0; i < weights.size(); i++) {
      this->updateFunction->initVariables(&variables[i*numVariables]);
    }
  }
}

void ChannelConvolutionLayer::initWeights(int mode, FTYPE range)
{
  if (mode == NPP_GLOROT) { // after Glorot and Bengio: the range shrinks with the number of connections of a unit on both sides, all biases = 0.0
    double limit = sqrt(6. / ((geometry.wideChannels + geometry.narrowChannels) * kernelSize * kernelSize));
    for (int i=0; i < numBiases; i++) {
      weights[i] = (FTYPE) 0;
    }
    for (int i=numBiases; i < numWeights; i++) {
      weights[i] = (FTYPE)((2.0 * limit * drand48()) - limit);
    }
  }
  else {
    for (int i=0; i < numWeights; i++) {
      weights[i] = (FTYPE)((2.0 * range * drand48()) - range);
    }
  }
}

void ChannelConvolutionLayer::copyWeights(const BasicLayerType* layer)
{
  const ChannelConvolutionLayer* clayer = dynamic_cast<const ChannelConvolutionLayer*> (layer);
  if (!clayer) {
    cerr << "Tried to copy weights from a layer of a different type." << endl;
    exit(1);
  }
  if (!weights.size()) {
    connectLayer(net->layers[layerId-1]);
  }
  if (clayer->weights.size() != weights.size() || clayer->numUnits != numUnits) {
    cerr << "The target layer has not the same size and kernels as the source layer." << endl;
    exit(1);
  }
  weights = clayer->weights;
}


#ifdef __APPLE__
#pragma mark -
#pragma mark Sums over the connections, with loops
#endif

// All three walk the maps row by row: for one weight of a kernel, a row of
// the narrow side and the row of the wide side under it are two plain arrays
// (with a stride on the wide side, if the step is larger than 1). These inner
// loops are what the compiler vectorizes.

void ChannelConvolutionLayer::gatherLoops(const Geometry& g, const FTYPE* kernels, const FTYPE* wide, FTYPE* narrow)
{
  const int k = g.kernel, s = g.step, columns = g.narrowCols;
  for (int n=0; n < g.narrowChannels; n++) {
    for (int y=0; y < g.narrowRows; y++) {
      FTYPE* NPP2_RESTRICT to = narrow + (size_t)(n * g.narrowRows + y) * columns;
      for (int c=0; c < g.wideChannels; c++) {
        for (int ky=0; ky < k; ky++) {
          const FTYPE* row = wide + (size_t)(c * g.wideRows + y * s + ky) * g.wideCols;
          const FTYPE* kernelRow = kernels + ((size_t)(n * g.wideChannels + c) * k + ky) * k;
          for (int kx=0; kx < k; kx++) {
            const FTYPE weight = kernelRow[kx];
            const FTYPE* NPP2_RESTRICT from = row + kx;
            if (s == 1) {
              for (int x=0; x < columns; x++) to[x] += weight * from[x];
            }
            else {
              for (int x=0; x < columns; x++) to[x] += weight * from[x * s];
            }
          }
        }
      }
    }
  }
}

void ChannelConvolutionLayer::scatterLoops(const Geometry& g, const FTYPE* kernels, const FTYPE* narrow, FTYPE* wide)
{
  const int k = g.kernel, s = g.step, columns = g.narrowCols;
  for (int n=0; n < g.narrowChannels; n++) {
    for (int y=0; y < g.narrowRows; y++) {
      const FTYPE* NPP2_RESTRICT from = narrow + (size_t)(n * g.narrowRows + y) * columns;
      for (int c=0; c < g.wideChannels; c++) {
        for (int ky=0; ky < k; ky++) {
          FTYPE* row = wide + (size_t)(c * g.wideRows + y * s + ky) * g.wideCols;
          const FTYPE* kernelRow = kernels + ((size_t)(n * g.wideChannels + c) * k + ky) * k;
          for (int kx=0; kx < k; kx++) {
            const FTYPE weight = kernelRow[kx];
            FTYPE* NPP2_RESTRICT to = row + kx;
            if (s == 1) {
              for (int x=0; x < columns; x++) to[x] += weight * from[x];
            }
            else {
              for (int x=0; x < columns; x++) to[x * s] += weight * from[x];
            }
          }
        }
      }
    }
  }
}

// the sum of the products of two rows. Eight sums side by side instead of
// one: the compiler may not reorder the additions of a single sum, so it
// could not vectorize it.
static inline FTYPE rowProduct(const FTYPE* NPP2_RESTRICT a, const FTYPE* NPP2_RESTRICT b, int count)
{
  FTYPE sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int x = 0;
  for (; x + 8 <= count; x += 8) {
    for (int j=0; j < 8; j++) sums[j] += a[x+j] * b[x+j];
  }
  FTYPE sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
  for (; x < count; x++) sum += a[x] * b[x];
  return sum;
}

void ChannelConvolutionLayer::gradientLoops(const Geometry& g, const FTYPE* narrow, const FTYPE* wide, FTYPE* dKernels)
{
  const int k = g.kernel, s = g.step, columns = g.narrowCols;
  for (int n=0; n < g.narrowChannels; n++) {
    for (int c=0; c < g.wideChannels; c++) {
      for (int ky=0; ky < k; ky++) {
        for (int kx=0; kx < k; kx++) {
          FTYPE sum = 0;
          for (int y=0; y < g.narrowRows; y++) {
            const FTYPE* a = narrow + (size_t)(n * g.narrowRows + y) * columns;
            const FTYPE* b = wide + (size_t)(c * g.wideRows + y * s + ky) * g.wideCols + kx;
            if (s == 1) {
              sum += rowProduct(a, b, columns);
            }
            else {
              for (int x=0; x < columns; x++) sum += a[x] * b[x * s];
            }
          }
          dKernels[((size_t)(n * g.wideChannels + c) * k + ky) * k + kx] += sum;
        }
      }
    }
  }
}


#ifdef __APPLE__
#pragma mark -
#pragma mark Sums over the connections, with a matrix product
#endif

// The unfolded matrix has a row for each weight of a kernel (map of the wide
// side, ky, kx) and a column for each place of the kernel (y, x). Then the
// maps of the narrow side, one row per map, are kernels times this matrix.

void ChannelConvolutionLayer::unfold(const Geometry& g, const FTYPE* wide, FTYPE* matrix)
{
  const int k = g.kernel, s = g.step, columns = g.narrowCols, places = g.places();
  for (int c=0; c < g.wideChannels; c++) {
    for (int ky=0; ky < k; ky++) {
      for (int kx=0; kx < k; kx++) {
        FTYPE* to = matrix + (size_t)((c * k + ky) * k + kx) * places;
        for (int y=0; y < g.narrowRows; y++, to += columns) {
          const FTYPE* from = wide + (size_t)(c * g.wideRows + y * s + ky) * g.wideCols + kx;
          if (s == 1) {
            memcpy(to, from, sizeof(FTYPE) * columns);
          }
          else {
            for (int x=0; x < columns; x++) to[x] = from[x * s];
          }
        }
      }
    }
  }
}

void ChannelConvolutionLayer::fold(const Geometry& g, const FTYPE* matrix, FTYPE* wide)
{
  const int k = g.kernel, s = g.step, columns = g.narrowCols, places = g.places();
  for (int c=0; c < g.wideChannels; c++) {
    for (int ky=0; ky < k; ky++) {
      for (int kx=0; kx < k; kx++) {
        const FTYPE* NPP2_RESTRICT from = matrix + (size_t)((c * k + ky) * k + kx) * places;
        for (int y=0; y < g.narrowRows; y++, from += columns) {
          FTYPE* NPP2_RESTRICT to = wide + (size_t)(c * g.wideRows + y * s + ky) * g.wideCols + kx;
          for (int x=0; x < columns; x++) to[x * s] += from[x];
        }
      }
    }
  }
}

void ChannelConvolutionLayer::gatherMatrix(const Geometry& g, const FTYPE* kernels, const FTYPE* unfoldedWide, FTYPE* narrow)
{
  CBLAS(gemm)(CblasRowMajor, CblasNoTrans, CblasNoTrans, g.narrowChannels, g.places(), g.kernelWeights(),  // narrow += kernels * unfolded
              1., kernels, g.kernelWeights(), unfoldedWide, g.places(), 1., narrow, g.places());
}

void ChannelConvolutionLayer::gradientMatrix(const Geometry& g, const FTYPE* narrow, const FTYPE* unfoldedWide, FTYPE* dKernels)
{
  CBLAS(gemm)(CblasRowMajor, CblasNoTrans, CblasTrans, g.narrowChannels, g.kernelWeights(), g.places(),    // dKernels += narrow * unfolded^T
              1., narrow, g.places(), unfoldedWide, g.places(), 1., dKernels, g.kernelWeights());
}

void ChannelConvolutionLayer::scatterMatrix(const Geometry& g, const FTYPE* kernels, const FTYPE* narrow, FTYPE* room, FTYPE* wide)
{
  CBLAS(gemm)(CblasRowMajor, CblasTrans, CblasNoTrans, g.kernelWeights(), g.places(), g.narrowChannels,    // room = kernels^T * narrow, still unfolded
              1., kernels, g.kernelWeights(), narrow, g.places(), 0., room, g.places());
  fold(g, room, wide);
}


#ifdef __APPLE__
#pragma mark -
#pragma mark Propagating
#endif

void ChannelConvolutionLayer::addBiases(FTYPE* netinRow) const
{
  if (shareBias) {
    const int mapUnits = mapRows * numCols;
    for (int m=0; m < channels; m++) {
      const FTYPE value = weights[m];
      FTYPE* map = netinRow + (size_t)m * mapUnits;
      for (int i=0; i < mapUnits; i++) map[i] = value;
    }
  }
  else {
    memcpy(netinRow, &weights[0], sizeof(FTYPE) * numUnits);
  }
}

void ChannelConvolutionLayer::biasGradient(const FTYPE* dEdnetRow, FTYPE* dBiases) const
{
  if (shareBias) {
    const int mapUnits = mapRows * numCols;
    for (int m=0; m < channels; m++) {
      const FTYPE* map = dEdnetRow + (size_t)m * mapUnits;
      FTYPE sum = 0;
      for (int i=0; i < mapUnits; i++) sum += map[i];
      dBiases[m] += sum;
    }
  }
  else {
    for (int i=0; i < numUnits; i++) dBiases[i] += dEdnetRow[i];
  }
}

void ChannelConvolutionLayer::forwardPass(FTYPE *input, int copy, int rows)
{
  const int previousUnits = net->layers[layerId-1]->numUnits;
  const FTYPE* kernels = &weights[numBiases];
  FTYPE* room = useMatrix ? &unfolded[(size_t)geometry.kernelWeights() * geometry.places() * copy] : 0;

  for (int r=0; r < rows; r++) { // one pattern after the other
    const FTYPE* in = input + (size_t)r * (previousUnits+1) + 1;  // skip the bias unit
    int pos = copyPos(copy) + r*(numUnits+1);
    FTYPE* netinRow = &netin[pos+1];

    addBiases(netinRow);
    if (!transposed) {  // the previous layer is the wide side
      if (useMatrix) {
        unfold(geometry, in, room);
        gatherMatrix(geometry, kernels, room, netinRow);
      }
      else {
        gatherLoops(geometry, kernels, in, netinRow);
      }
    }
    else {              // this layer is the wide side
      if (useMatrix) {
        scatterMatrix(geometry, kernels, in, room, netinRow);
      }
      else {
        scatterLoops(geometry, kernels, in, netinRow);
      }
    }
    activate(netinRow, &out[pos+1], numUnits);
  }
}

void ChannelConvolutionLayer::backwardPass(FTYPE *dedout, int copy, int rows)
{
  for (int r=0; r < rows; r++) { // one pattern after the other
    int pos = copyPos(copy) + r*(numUnits+1);
    derive(&dEdo[pos+1], &out[pos+1], &netin[pos+1], &dEdnet[pos+1], numUnits);

    if (getLayerType() == INPUT_LAYER) {
      if (dedout) memcpy(dedout + r*(numUnits+1), &(dEdnet[pos+1]), sizeof (FTYPE) * numUnits);
      continue; // ready. Otherwise calc derivs for weights and output of previous layer.
    }

    const BasicLayerType* previous = net->layers[layerId-1];
    const int previousUnits = previous->numUnits;
    const FTYPE* previousOut = &previous->out[previous->copyPos(copy) + (size_t)r*(previousUnits+1) + 1];
    const FTYPE* kernels = &weights[numBiases];
    const FTYPE* own = &dEdnet[pos+1];
    FTYPE* dWeights = &dEdw[(size_t)numWeights * copy];  // sum up in copy-th copy of dEdw
    FTYPE* dKernels = dWeights + numBiases;
    FTYPE* room = useMatrix ? &unfolded[(size_t)geometry.kernelWeights() * geometry.places() * copy] : 0;
    FTYPE* dedoutRow = dedout ? dedout + (size_t)r*(previousUnits+1) : 0;
    if (dedoutRow) memset(dedoutRow, 0, sizeof(FTYPE) * previousUnits);

    biasGradient(own, dWeights);
    if (!transposed) {  // this layer is the narrow side
      if (useMatrix) {
        unfold(geometry, previousOut, room);
        gradientMatrix(geometry, own, room, dKernels);
        if (dedoutRow) scatterMatrix(geometry, kernels, own, room, dedoutRow);
      }
      else {
        gradientLoops(geometry, own, previousOut, dKernels);
        if (dedoutRow) scatterLoops(geometry, kernels, own, dedoutRow);
      }
    }
    else {              // this layer is the wide side
      if (useMatrix) {
        unfold(geometry, own, room);
        gradientMatrix(geometry, previousOut, room, dKernels);
        if (dedoutRow) gatherMatrix(geometry, kernels, room, dedoutRow);
      }
      else {
        gradientLoops(geometry, previousOut, own, dKernels);
        if (dedoutRow) gatherLoops(geometry, kernels, own, dedoutRow);
      }
    }
  }
}

void ChannelConvolutionLayer::updateWeights(int numThreads)
{
  if (!updateFunction || !weights.size() || !variables.size()) {
    cerr << "Layer " << layerId << " not correctly initialized." << endl;
    exit(1);
  }
  if (numThreads > 1) {
    for (int i=1; i <= numThreads; i++) {
      CBLAS(axpy)(numWeights, 1., &dEdw[(size_t)numWeights*i], 1, &dEdw[0], 1); // sum the partial sums of the derivatives
      CBLAS(scal)(numWeights, 0., &dEdw[(size_t)numWeights*i], 1);              // and set the copies back to zero (for the next iteration)
    }
  }
  int numVariables = updateFunction->getNumVariables();
  for (int pos=0; pos < numWeights; pos++) {
    (*updateFunction) (&weights[pos], &delta[pos], &dEdw[pos], &variables[pos*numVariables]);
  }
}


#ifdef __APPLE__
#pragma mark -
#pragma mark Input and output
#endif

void ChannelConvolutionLayer::writeToStream(std::ostream& out) const
{
  BasicLayerType::writeToStream(out);
  out << channels << " " << kernelSize << " " << stepsize << " " << inputChannels << " "
      << (transposed ? 1 : 0) << " " << (shareBias ? 1 : 0) << " " << product << endl;
  if (getLayerType() == INPUT_LAYER) return; // no weights in input layer.
  out << weights.size() << endl;
  for (unsigned int i=0; i < weights.size(); i++) {
    out << weights[i] << " ";
  }
  out << endl;
}

void ChannelConvolutionLayer::readFromStream(std::istream& in)
{
  BasicLayerType::readFromStream(in);
  int isTransposed, sharesBias;
  in >> channels >> kernelSize >> stepsize >> inputChannels >> isTransposed >> sharesBias >> product;
  transposed = isTransposed != 0;
  shareBias = sharesBias != 0;
  if (channels < 1 || numRows % channels != 0) {
    cerr << "ERROR: The " << numRows << " rows of the layer are not " << channels << " maps of the same size." << endl;
    exit(1);
  }
  mapRows = numRows / channels;
  if (layerId == 0) return; // no weights in input layer.
  int size;
  in >> size;
  weights.assign(size, 0.);
  connectLayer(net->layers[layerId-1]);
  if ((int)weights.size() != size) {
    cerr << "ERROR: The layer has " << size << " weights in the file, but needs " << weights.size() << "." << endl;
    exit(1);
  }
  for (int i=0; i < size; i++) {
    in >> weights[i];
  }
}

REGISTER_LAYERTYPE(ChannelConvolutionLayer, "Convolution layer with channels: kernels span all maps of the previous layer. Loops or a matrix product instead of a list of connections. Also transposed, for decoders.")
