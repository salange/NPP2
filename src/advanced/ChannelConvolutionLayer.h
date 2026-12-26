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

/*  ChannelConvolutionLayer.h
 *  A convolution layer with channels, added in 2026.
 */

#ifndef _NPP2_CHANNEL_CONVOLUTION_LAYER_H_
#define _NPP2_CHANNEL_CONVOLUTION_LAYER_H_

#include "BasicLayerTypes.h"
#include <vector>

namespace NPP2 {

  /** How a ChannelConvolutionLayer calculates. */
  enum ConvolutionProduct {
    NPP_LOOPS=0,   ///< loops over the rows of the maps
    NPP_MATRIX,    ///< unfold the inputs under every place of a kernel into a matrix (im2col) and use one BLAS matrix product
    NPP_AUTO       ///< NPP_MATRIX for layers with at least 32 weights per kernel and 8 maps, NPP_LOOPS for the others (always, when built with -DNPP2_AUTO_MATRIX=OFF)
  };

  /** A convolution layer with channels: the layer consists of several maps
   * (channels) of the same size, and every kernel spans all maps of the
   * previous layer. This is what the ConvolutionLayer cannot do: there the
   * outputs of several kernels lie side by side in one map, and the next
   * layer's kernels run across them.
   *
   * The layer knows that it is a convolution. It has no list of connections
   * but loops over the rows of the maps, which the compiler turns into SIMD
   * instructions (or, for layers with many weights per kernel, a matrix
   * product of BLAS). All kernels share their weights over the map.
   *
   * Layout: a layer of c maps of h rows and w columns has numCols = w and
   * numRows = c * h: the maps lie below each other. Unit (map, y, x) is at
   * index 1 + (map * h + y) * w + x. An input layer with an RGB image thus
   * is a layer of w columns and 3 * h rows.
   *
   * Size: without a border a kernel is only placed where it lies completely
   * on the map, every stepsize units in both directions: a map of w columns
   * gives (w - kernelSize) / stepsize + 1 columns. With a border the kernels
   * also reach over the edge of the map by half their size (kernelSize / 2
   * units, for which the kernel size must be odd), and the part beyond the
   * edge is cut off: the centre of the first kernel lies on the first unit,
   * and w columns give (w - 1) / stepsize + 1 columns. This is what the
   * ConvolutionLayer calls overBoundary. A kernelSize of 1 mixes the maps
   * at each place and can reduce their number; steps larger than 1 reduce
   * the size of the maps. There is no pooling.
   *
   * Receptive fields: without shared weights every place of a kernel has
   * its own weights. The connections are the same, the layer is no longer
   * a convolution but a layer of receptive fields.
   *
   * The transposed layer is the counterpart for the decoder of an
   * autoencoder: it has the connections of a convolution layer from its
   * own (larger) maps to the (smaller) maps of the previous layer, used in
   * the other direction. Its weights are its own, as in the InvertedLayer.
   *
   * Weights: first the biases (one per map, or one per unit), then for each
   * map of the smaller side and each map of the larger side a kernel of
   * kernelSize * kernelSize weights, row by row. Without shared weights
   * each of these weights is a whole map of weights instead, one for every
   * place of the kernel, row by row. */
  struct ChannelConvolutionLayer : public BasicLayerType {

    class ChannelConvolutionLayerArguments : public BasicLayerArguments {
    public:
      int channels;        ///< number of maps of this layer
      int kernelSize;      ///< width and height of the kernels
      int stepsize;        ///< distance between two places of a kernel
      int inputChannels;   ///< number of maps of the previous layer
      bool transposed;     ///< the layer of a decoder (see the class)
      bool shareBias;      ///< one bias per map (true) or one per unit (false)
      int product;         ///< NPP_LOOPS, NPP_MATRIX or NPP_AUTO
      bool shareWeights;   ///< a kernel has the same weights at every place (true: convolution) or its own at each (false: receptive fields)
      bool border;         ///< kernels reach over the edge of the map by half their size (see the class)
      /** A convolution layer whose size follows from the previous layer. */
      ChannelConvolutionLayerArguments(int channels, int kernelSize, int stepsize=1, int inputChannels=1, bool shareBias=true, int product=NPP_AUTO, bool shareWeights=true, bool border=false);
      /** A layer with maps of the given size. Needed for transposed layers,
       * whose size does not follow from the previous layer. */
      ChannelConvolutionLayerArguments(int mapCols, int mapRows, int channels, int kernelSize, int stepsize, int inputChannels, bool transposed, bool shareBias=true, int product=NPP_AUTO, bool shareWeights=true, bool border=false);
    };

    /** The maps on both sides of the connections and the kernels between
     * them. "wide" is the side with the larger maps: the previous layer of a
     * convolution layer, the layer itself when it is transposed. */
    struct Geometry {
      int wideCols, wideRows, wideChannels;
      int narrowCols, narrowRows, narrowChannels;
      int kernel, step;
      int pad;             ///< units by which the kernels reach over the edge of the wide maps: 0 or kernel / 2
      int places() const { return narrowCols * narrowRows; }               ///< places of a kernel on a map
      int kernelWeights() const { return wideChannels * kernel * kernel; } ///< weights of one map of the narrow side
    };

    int channels;          ///< number of maps
    int mapRows;           ///< rows of one map (numRows = channels * mapRows)
    int kernelSize;
    int stepsize;
    int inputChannels;
    bool transposed;
    bool shareBias;
    int product;           ///< as given: NPP_LOOPS, NPP_MATRIX or NPP_AUTO
    bool shareWeights;
    bool border;
    bool useMatrix;        ///< what product became for this layer. Never with receptive fields: they have no kernel to multiply with
    Geometry geometry;
    int numBiases;         ///< channels or numUnits

    std::vector<FTYPE> weights;   ///< biases, then kernels
    std::vector<FTYPE> delta;
    std::vector<FTYPE> variables;
    std::vector<FTYPE> dEdw;      ///< a copy for each copy of the net
    std::vector<FTYPE> unfolded;  ///< room for the unfolded inputs of one pattern, for each copy of the net (NPP_MATRIX)

    void forwardPass(FTYPE *input, int copy=0, int rows=1);
    void backwardPass(FTYPE *dedo, int copy=0, int rows=1);
    void updateWeights(int numCopies=0);
    void updatePart(int first, int end, int numCopies); ///< sums the derivatives of the copies and updates the weights from first up to end. Used by the threads of updateWeights.
    void connectLayer(const BasicLayerType* previousLayer);
    void initWeights(int mode, FTYPE range);
    void setUpdateFunction(const UpdateFunction* updateFunction);
    void writeToStream(std::ostream& out) const;
    void readFromStream(std::istream& in);
    void copyWeights(const BasicLayerType* layer);
    LayerArguments* getArguments() const;

    /** the weight between unit (wideMap, y * step + ky - pad, x * step + kx -
     * pad) and unit (narrowMap, y, x). With shared weights it is the same
     * for all y and x. */
    FTYPE& kernelWeight(int narrowMap, int wideMap, int ky, int kx, int y=0, int x=0);
    /** the bias of the unit at index (starting at 0) of this layer */
    FTYPE& bias(int unit);

    ChannelConvolutionLayer();
    ChannelConvolutionLayer(Net* net, int layerId, const LayerArguments* args);
    ~ChannelConvolutionLayer();

    // The three sums over the connections, each for one pattern and with
    // loops or with a matrix product. wide and narrow point to the first
    // unit of the two sides, kernels to the first weight after the biases.

    /** narrow += kernels * wide: what a convolution layer does forward */
    static void gatherLoops(const Geometry& g, const FTYPE* kernels, const FTYPE* wide, FTYPE* narrow);
    /** wide += kernels^T * narrow: what a convolution layer does backward */
    static void scatterLoops(const Geometry& g, const FTYPE* kernels, const FTYPE* narrow, FTYPE* wide);
    /** dKernels += narrow * wide^T: the derivatives for the kernels */
    static void gradientLoops(const Geometry& g, const FTYPE* narrow, const FTYPE* wide, FTYPE* dKernels);

    /** writes the units of wide that lie under every place of a kernel into
     * the rows of a matrix: one row per kernel weight, one column per place */
    static void unfold(const Geometry& g, const FTYPE* wide, FTYPE* matrix);
    /** the opposite: adds the matrix to the units of wide */
    static void fold(const Geometry& g, const FTYPE* matrix, FTYPE* wide);
    static void gatherMatrix(const Geometry& g, const FTYPE* kernels, const FTYPE* unfoldedWide, FTYPE* narrow);
    static void scatterMatrix(const Geometry& g, const FTYPE* kernels, const FTYPE* narrow, FTYPE* room, FTYPE* wide);
    static void gradientMatrix(const Geometry& g, const FTYPE* narrow, const FTYPE* unfoldedWide, FTYPE* dKernels);

    // The same three sums for receptive fields, for several patterns at
    // once: fields points to the maps of weights, wide and narrow to the
    // first unit of the first pattern, and the strides lead from one pattern
    // to the next. The patterns are the inner loop, so that a row of weights
    // serves all of them before the next one is fetched.
    static void gatherFields(const Geometry& g, const FTYPE* fields, const FTYPE* wide, size_t wideStride, FTYPE* narrow, size_t narrowStride, int patterns);
    static void scatterFields(const Geometry& g, const FTYPE* fields, const FTYPE* narrow, size_t narrowStride, FTYPE* wide, size_t wideStride, int patterns);
    static void gradientFields(const Geometry& g, const FTYPE* narrow, size_t narrowStride, const FTYPE* wide, size_t wideStride, FTYPE* dFields, int patterns);

  protected:
    void setUp(const ChannelConvolutionLayerArguments* args); ///< takes the arguments and checks them against the previous layer
    void addBiases(FTYPE* netinRow) const;                     ///< sets the net inputs of a pattern to the biases
    void biasGradient(const FTYPE* dEdnetRow, FTYPE* dBiases) const;
  };

}

#endif
