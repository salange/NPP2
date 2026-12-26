#ifndef _npp2_netgenerator_h_
#define _npp2_netgenerator_h_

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

/*  NetGenerator.h
 *  Created by Sascha Lange on 25.11.08.
 */

#include <vector>

namespace NPP2 {

  class Net;

  /** NetGenerators are used to construct complex networks with only the 
   * help of a few parameters. Derived classes may construct networks of
   * arbitrary complex structures. Implemented to wrap the construction of
   * various deep autoencoder networks. */
  class NetGenerator {
  public:
    
    /** desructs the generator. */
    virtual ~NetGenerator() {};
    
    /**
     * generates a net according to some internal definitions and algorithms. */
    virtual Net* generateNet(int targetDim) const=0;
    
  };

  /** NetGenerator for constructing deep autoencoders. Uses several locally
   * connected layers in the numRecptLayers outermost layers and 
   * FullyConnectedLayers afterwards. */
  class ConvolutionNetGenerator : public NetGenerator {
  public:
    
    /** Constructs a generator with the specified parameters. With the help
     * of the parameters its possible to construct a whole range of autoencoders:
     * autoencoders with and without receptive fields, with or without 
     * weight-sharing and with smaller or larger reduction factors from layer
     * to layer. More detailed explanations of the parameters can be found in 
     * the documentation of the ConvolutionLayer .
     *
     * \param widht         width of input layer (matches width of image)
     * \param height        height of input layer (matches height of image)
     * \param numCopies     number of internal copies of the weights. Limits the 
     *                      number of threads during training.
     * \param fieldWidth    width of the receptive fields / kernels
     * \param sharedWeights indicates whether or not to use shared weights
     * \param numKernels    number of kernels at each place of the input layer
     * \param reductionBase factor for reducing the size of the dimensions 
     * \param shareBias     indicates whether or not to share the bias weight
     * \param overlapping   should kernels overlap at the image borders?
     * \param numRecptLayers number of layers with sparse connection structure */
    ConvolutionNetGenerator(int width, int height, int numCopies, 
                            int fieldWidth = 9, bool shareWeights=true, 
                            int numKernels=1, double reductionBase=2., 
                            bool shareBias=false, bool overlapping=true, 
                            int numReceptLayers=2);
    
    /** destructs the generator. */
    ~ConvolutionNetGenerator();

    /** generate a net with the specified dimension of the code layer. */
    virtual Net* generateNet(int targetDim) const 
    { return generateNet(targetDim, 0); }
    
    /** generate a net with the specified dimensions of the code layer and
     * and layers directly adjacent to the code layer. This method can be used
     * to exactly specify the very last reduction from the last hidden layer
     * to the code layer. Experience has shown that this reduction should be
     * much larger than that of previous layers; typically using a factor
     * much larger than 2 (e.g. from 10 neurons directly to two neurons in the
     * code layer). Setting this "correctly" can have a large influence on the
     * results. */
    virtual Net* generateNet(int targetDim, int minSecondLast) const;
    
    /** Since December 2026 the generator builds its nets of 
     * ChannelConvolutionLayers, which calculate the same connections several
     * times faster. Set this to true to get the ConvolutionLayers and 
     * InvertedLayers it built before. With one kernel and sizes that the 
     * steps divide, both nets are the same up to rounding. They differ
     * - with several kernels: their outputs are maps of their own now, and
     *   the kernels of the next layer span all of them. Before they lay side
     *   by side in one map, and the next kernels ran across them.
     * - where a step does not divide the size of a map: the ConvolutionLayer
     *   adds a kernel at the far edge, the ChannelConvolutionLayer does not.
     * Nets of the new layers are saved as such and need this version of 
     * n++2 to be loaded. */
    bool useListLayers;
    
  protected:
    Net* generateChannelNet(int targetDim, int minSecondLast) const; ///< the net of ChannelConvolutionLayers
    int width;           
    int height;
    int numCopies;
    int fieldWidth;
    bool shareWeights;
    int numKernels;
    double reductionBase;
    bool shareBias;
    bool overlapping;
    int numReceptLayers;
  };
  
  /** NetGenerator for deep autoencoders of ChannelConvolutionLayers: 
   * convolution layers with channels in the encoder, fully connected layers
   * down to the code layer and up again, and the transposed convolution
   * layers in the decoder. The decoder mirrors the encoder exactly: every
   * layer has the size of its counterpart.
   *
   * Steps of the convolution layers reduce the size of the maps, kernels
   * of size 1 their number. There is no pooling. */
  class ChannelConvolutionNetGenerator : public NetGenerator {
  public:
    /** The input: channels maps of the given size, below each other in the
     * input pattern (first all rows of the first map, then the second). */
    ChannelConvolutionNetGenerator(int width, int height, int channels, int numCopies);
    ~ChannelConvolutionNetGenerator();
    
    /** adds a convolution layer to the encoder (and its counterpart to the 
     * decoder): its number of maps, the size of its kernels and their step */
    void addConvolution(int channels, int kernelSize, int stepsize=1);
    /** adds a fully connected layer between the last convolution layer and
     * the code layer (and its counterpart behind the code layer) */
    void addHidden(int numUnits);
    
    int activation;   ///< activation function of all layers but the output layer: NPP_LOGISTIC (default) or NPP_RELU
    int output;       ///< activation function of the output layer: NPP_LOGISTIC (default, for inputs in 0..1) or NPP_LINEAR
    bool shareBias;   ///< one bias per map (default) or one per unit
    int product;      ///< how the convolution layers calculate: NPP_AUTO (default), NPP_LOOPS or NPP_MATRIX
    bool shareWeights;///< convolution layers (default) or, with false, layers of receptive fields
    bool border;      ///< kernels reach over the edge of the maps by half their size: steps of 1 then keep the size of the maps
    
    /** generates a net with the given number of units in the code layer. The
     * weights are initialized after Glorot. */
    virtual Net* generateNet(int targetDim) const;
    
  protected:
    struct Convolution { int channels, kernelSize, stepsize; };
    int width;
    int height;
    int channels;
    int numCopies;
    std::vector<Convolution> convolutions;
    std::vector<int> hidden;
  };
  
}

#endif

