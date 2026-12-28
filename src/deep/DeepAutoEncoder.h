#ifndef _DEEPAUTOENCODER_H_
#define _DEEPAUTOENCODER_H_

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


/*  DeepAutoEncoder.h
 *  Created by Sascha Lange on 03.10.08.
 */

#include <iostream>
#include <vector>
#include <functional>
#include "functions.h"  // FTYPE

namespace NPP2 {

  class Net;
  class PatternSet;

  /** Training parameters for the layer-wise pre-training phase. For
   * each layer that is trained during the pre-training phase, you can provide
   * an individual set of training parameters. */
  struct CascadeParams {
    int epochs;        ///< number of epochs to train the layer
    double deltaMax;   ///< RProp's deltaMax parameter to use with the layer
    double deltaStart; ///< RProp's delta0 parameter to use with the layer
    double decay;      ///< RProp's weight-decay paraemter to use with the layer
    
    /** Constructs a parameter set for layer-wise pre-training a single layer. */
    CascadeParams(double deltaMax=0.1, int epochs=50, 
                  double deltaStart=-.1, double decay=-.1) 
      : epochs(epochs), deltaMax(deltaMax), deltaStart(deltaStart), decay(decay) 
    {}
  };

  /** Training parameters of one stage of DeepAutoEncoder::incrementalTrain. 
   * The two rates replace the first parameter of the net's update function
   * (Adam: the learning rate, RProp: the first step) in this stage only. 
   * With 0 the stage uses the value the net was given. A small rate lets a 
   * new pair of layers find its place without tearing apart what the layers
   * around it have learned. */
  struct StageParams {
    int warmupEpochs;  ///< epochs in which only the two layers new in this stage learn; the layers of the earlier stages are held
    int epochs;        ///< epochs in which all layers of the stage learn
    FTYPE warmupRate;  ///< first parameter of the update function during the warm-up, 0: as the net has it
    FTYPE rate;        ///< first parameter of the update function while all layers learn, 0: as the net has it
    
    /** Constructs the parameters of one stage. */
    StageParams(int warmupEpochs=20, int epochs=50, FTYPE warmupRate=0, FTYPE rate=0)
      : warmupEpochs(warmupEpochs), epochs(epochs), warmupRate(warmupRate), rate(rate)
    {}
  };
  
  /** What one stage of DeepAutoEncoder::incrementalTrain reached. The errors
   * are mean squared errors per output unit of the stage's autoencoder, all
   * measured the same way: by testing, not as a side product of training. */
  struct StageResult {
    int stage;         ///< number of the stage, starting with 0 for the outermost pair of layers
    int layerCount;    ///< number of layers of the stage's autoencoder, including the input layer
    double mseStart;   ///< error on the training patterns before the stage trains: the new layers are untrained
    double mseWarmup;  ///< error on the training patterns after the warm-up of the new layers
    double mseEnd;     ///< error on the training patterns at the end of the stage
    double mseTest;    ///< error on the test patterns at the end of the stage, or -1 without test patterns
  };

  /** This class trains an encoder and a decoder for a given pattern set. This is
   * done by training the combined encoding-decoding MLP on the id operator and 
   * splitting the net in its encoding and decoding parts afterwards. The
   * auto-encoder is first trained using a layer-wise pretraining procedure, where
   * layers are trained individually. Afterwards, the pretrained weights are 
   * finetuned using the "standard" learning method. This class does not 
   * create a neural network, but wraps around an already constructed neural net.
   * This net is assumed to have an appropriate structure (autoencoder with
   * "symmetric" layer-sizes). An appropriate autoencoder can be constructed
   * using the ConvolutionNetGenerator. 
   *
   * \attention the values of the patterns are expected to be scaled to [0,1].
   *            for the training procedure only the input patterns are used (for
   *            both sides of the id-realizing net). Target patterns, if
   *            specified at all. */
  class DeepAutoEncoder {
  public:
    
    /** Constructs a DeepAutoEncoder around the given neural network. The 
     * network needs to have the appropriate structure. This class adds
     * only the facilities for the layer-wise pretraining and for deriving
     * encoder and decoder from the given net (by copying structure and weights). 
     * The parameter own determines, whether or not the given net should be
     * deleted when the DeepAutoEncoder is deconstructed. */
    DeepAutoEncoder(Net* net, bool own=true);
    
    /** Deconstructs the DeepAutoEncoder and deletes the given net, if 
     * ownership was handed to the DeepAutoEncoder instance. */
    ~DeepAutoEncoder();
    
    /** finetraining of the autoencoder network for numEpochs on the given
     * PatternSet.
     * \param patternSet  training pattern to use during training. Will only 
     *                    use the input pattern and ignore targets, as the net is 
     *                    trained on the id function.
     * \param numEpochs   number of epochs to train the network (trains at least
     *                    1 epoch)
     * \param out         output stream for printing-out human readable status
     * \param testpattern additional pattern set for testing the network during
     *                    training. The procedure will determine the test error
     *                    on this set after every 10 training epochs and print it 
     *                    out.
     * \param offset      added to the epoch for output purposes only. May be used
     *                    when continuing to train an already trained net in order
     *                    to produce a correct, plotable numbering of epochs.
     * \param numBatches  optional training in mini-batches. If >1, splits the
     *                    training set into numBatches parts and does a weight
     *                    update after processing a part.    
     * \return the training error (total sum of squares, tss). */
    double train(const PatternSet& patternSet, 
                 int numEpochs=0, std::ostream& out = std::cout,
                 const PatternSet* testpattern=0, int offset=0, 
                 int numBatches = 1); 
    
    /** applies layer-wise pre-training to the whole autoencoder. Starts with
     * the two outermost layers, puts them in a shallow autoencoder network and
     * trains them on the input pattern in the PatternSet. Afterwards, continues
     * with the next layers (working towards the center layer) and trains them
     * on reproducing the activations of the previous layers. The implementation
     * copies the weights to a newly constructed shallow autoencoder of the
     * same structure, trains that net and copies the resulting weights back
     * to the deep autoencoder. Besides the PatternSet, expects a vector that 
     * has a set of training parameters for each layer-wise training. If the
     * vector is empty, uses the same standard parameters for all layers.
     *
     * The shallow autoencoders are trained with RProp and their own first
     * weights, whatever the net was given. Their layers have the activation
     * functions the layers have in the net. Layers of logistic units start 
     * with weights from -0.5 to 0.5, as they always did; with other units 
     * the weights are drawn after Glorot and Bengio (NPP_GLOROT), because 
     * weights that large are too large for units that do not saturate.
     * (Until December 2026 the shallow autoencoders always had logistic 
     * units: an autoencoder of ReLU units was worse after the pretraining 
     * than before.) */
    void pretrain(const PatternSet&, const std::vector<CascadeParams>& params = std::vector<CascadeParams>(0));
    
    /** applies layer-wise pre-training to the whole autoencoder. Starts with
     * the two outermost layers, puts them in a shallow autoencoder network and
     * trains them on the input pattern in the PatternSet. Afterwards, continues
     * with the next layers (working towards the center layer) and trains them
     * on reproducing the activations of the previous layers. The implementation
     * copies the weights to a newly constructed shallow autoencoder of the
     * same structure, trains that net and copies the resulting weights back
     * to the deep autoencoder. Besides the PatternSet, expects a vector that 
     * has a set of training parameters for each layer-wise training. If the
     * vector is empty, uses the same standard parameters for all layers.
     * This version of the training procedure uses mini-batches. */    
    void pretrain(const PatternSet&, int numMiniBatches, const std::vector<CascadeParams>& params = std::vector<CascadeParams>(0));
    
    /** called by incrementalTrain at the end of each stage with the number
     * of the stage and the stage's trained autoencoder. */
    typedef std::function<void(int stage, Net& stageNet)> StageObserver;
    
    /** called by incrementalTrain after each epoch with the number of the 
     * stage, the number of the epoch within the stage (counted from 0, 
     * through warm-up and training of all layers), whether it was an epoch
     * of the warm-up, the mean squared error per output unit as the epoch
     * measured it while it trained, and the stage's autoencoder. Made for 
     * drawing learning curves while the training runs. */
    typedef std::function<void(int stage, int epoch, bool warmup, double mse, Net& stageNet)> EpochObserver;
    
    /** trains the autoencoder from the outside in, as an alternative to 
     * pretrain. Like pretrain it starts with a shallow autoencoder made of 
     * the two outermost layers. Unlike pretrain, every further stage does 
     * not train a pair of layers on the activations of the stage before, 
     * but puts the next encoder layer and the next decoder layer into the 
     * middle of the autoencoder trained so far and trains that whole 
     * autoencoder on the patterns themselves. So the error of every stage is
     * the error of reconstructing the patterns. It is small in the first 
     * stage and should rise only a little from stage to stage, as the code 
     * gets narrower: a stage where it jumps is a stage that did not work.
     *
     * A stage has two parts. In the warm-up only its two new layers learn 
     * and the layers of the earlier stages are held, so that the untrained 
     * layers in the middle do not disturb what the others have learned. Then
     * all layers of the stage learn. The first stage has nothing to hold: 
     * its warm-up epochs are ordinary epochs.
     *
     * The method uses the net as it is given: its update function with its 
     * parameters, its activation functions, and its weights as the starting 
     * weights of every layer. Set these before calling it (setUpdateFunc, 
     * initWeights). After the last stage the net holds the weights of the 
     * whole trained autoencoder; train may continue from there.
     * \param patterns       training patterns; only the inputs are used
     * \param params         parameters of the stages, the outermost first. 
     *                       Stages without parameters use the standard values.
     * \param testPatterns   optional patterns that are not trained on, for the
     *                       test error of each stage
     * \param out            stream for a line of results per stage
     * \param numMiniBatches weight updates per epoch (see Net::train)
     * \param observer       optional function called at the end of each stage
     * \param firstStage     stage to start with. With a value above 0 the 
     *                       layers of the stages before it are taken as 
     *                       trained, as in a net that was saved after an 
     *                       earlier stage (a checkpoint) and loaded again.
     * \param epochObserver  optional function called after each epoch
     * \return the results of the stages that were trained, the outermost first */
    std::vector<StageResult> incrementalTrain(const PatternSet& patterns, 
                                              const std::vector<StageParams>& params = std::vector<StageParams>(0),
                                              const PatternSet* testPatterns = 0, 
                                              std::ostream& out = std::cout,
                                              int numMiniBatches = 1,
                                              const StageObserver& observer = StageObserver(),
                                              int firstStage = 0,
                                              const EpochObserver& epochObserver = EpochObserver());
    
    /** returns the number of stages of incrementalTrain, which is also the 
     * number of cascades of pretrain: one per pair of encoder and decoder layer. */
    int getStageCount() const;
    
    /** returns a newly constructed autoencoder of the given stage of 
     * incrementalTrain: the input layer, the stage+1 outermost encoder 
     * layers and the stage+1 outermost decoder layers of the autoencoder,
     * with its weights, activation functions and update function. The 
     * autoencoder of the last stage has all layers. */
    Net* deriveStageNet(int stage) const;
    
    /** returns a newly constructed net that is only the encoder part of
     * the autoencoder. Copies structure and weights from the autoencoder. */
    Net* deriveEncoderNet() const;
    /** returns a newly constructed net that is only the decoder part of
     * the autoencoder. Copies structure and weights from the autoencoder. */
    Net* deriveDecoderNet() const;
    
    /** returns the full autoencoder net inside this wrapping class. The
     * net can be used as ever other net in NPP2. */
    Net* getNet() { return fullNet; }
    
  protected:
    Net* fullNet;    ///< the autoencoder net passed to the constructor
    bool own;        ///< flag indicating whether the instance owns the net and thus should delete it, when being deconstructed.
  };
  
}


#endif
