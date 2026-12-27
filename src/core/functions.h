#ifndef _NPP2_FUNCTIONS_H_
#define _NPP2_FUNCTIONS_H_

/*****************************************************************************
 
 Copyright (c) 1994, 2009-2011, Martin Riedmiller, Sascha Lange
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
 *  File: functions.h
 *
 *  Created by Sascha Lange on 28.04.09.
 *  Based on n++ (c) 1994 Martin Riedmiller
 *  Last modified: 16.11.2011
 *
 *  Implementation of RProp.
 *  NOTE: Should be rather easy to port missing backprop from n++.
 */

#include <cmath>

#ifdef NPP2_DOUBLE            // build option of CMake: compute in 64 bit, as N++2 always did, instead of 32 bit
#define FTYPE double          ///< use single or double precision floating point number?
#define CBLAS(name) cblas_d##name  ///< BLAS function of the matching precision (s: float, d: double).
#else
#define FTYPE float
#define CBLAS(name) cblas_s##name
#endif

#define MAX_VARIABLES 10      ///< maximum number of variables for each connection between neurons
#define MAX_PARAMS 10         ///< maximum number of paramater to wheight update functions



#define MAX(a,b) ((a)>(b)?(a):(b))
#define MIN(a,b) ((a)<(b)?(a):(b))

namespace NPP2 {
  

  /** logistic activation function */
  inline FTYPE logistic(FTYPE x)
  {
    if (x >= 16.0) x = 16.0;     /* avoid under/overflow */
    if (x <= - 16.0) x = -16.0;
    return( (FTYPE) (1.0 / (1.0 + std::exp( -x))) );
  }
  
  /** derivative of the logistic function */
  inline FTYPE logistic_deriv(FTYPE output, FTYPE netin)
  {
    return((1.0 - output) * output);  // hack: after forward pass output equals logistic(netin)
  }
    
  /** rectified linear function (ReLU) */
  inline FTYPE relu(FTYPE x)
  {
    return(x > 0 ? x : (FTYPE) 0);
  }

  /** derivative of the rectified linear function */
  inline FTYPE relu_deriv(FTYPE output, FTYPE netin)
  {
    return(output > 0 ? 1.0 : 0.0);
  }

  /** linear (id) function */
  inline FTYPE linear(FTYPE x)
  {
    return(x);
  }
  
  /** derivative of the linear function (slope = 1) */
  inline FTYPE linear_deriv(FTYPE, FTYPE)
  {
    return(1.0);
  }
    
  /** Abstract base class of all update functions. Basically the update
   * function initializes the "internal" variales that are attached to 
   * each neuron and then somehow updates the weight whenever called.*/
  class UpdateFunction {
  public:
    /** constructs an update function. */
    UpdateFunction();
    /** calculates a weight change (delta) given the present derivative of the
     * error in respect to the connection's weight and then applies the change
     * to the weight (weight += delta). Implementations may use the variables
     * attached to each weight for storing internal intermediate results and 
     * values (e.g. in order to realize a momentum term for each weight). */
    virtual void operator() (FTYPE* weight, FTYPE* delta, FTYPE* dEdw, FTYPE* variables)=0;
    /** the same for count weights that lie one after the other, with their
     * deltas, derivatives and variables: one call instead of one per weight.
     * RProp and Adam implement it without further virtual calls. The default
     * calls operator() for each weight. */
    virtual void updateMany(FTYPE* weights, FTYPE* deltas, FTYPE* dEdw, FTYPE* variables, int count);
    /** set the parameter vector (semantics depend on particular implementation. */
    virtual void setParameters(const FTYPE* params)=0;
    /** get the parameter vector */
    virtual void getParameters(FTYPE* params) const=0;
    /** get the number of variables this update function uses. */
    inline   int getNumVariables() const { return numVariables; }
    /** called at the start of the procedure to give the update function a chance
     * to fill the variables at a neuron with the desired starting values */
    virtual void initVariables(FTYPE* variables) const=0;
    
    /** clones this update function by copying it's parameters. */
    virtual UpdateFunction* clone() const=0;
    
    /** cleans up all data structures associated with this update function. */
    virtual ~UpdateFunction() {}
  protected:
    int numVariables;  ///< how many "internal" variables does this update function use? These variables are stored at each weight.
  };

  /** Implements Riedmiller's Resilient propagation (RProp). */
  class RPROP : public UpdateFunction {
  public:
    virtual void operator() (FTYPE* weight, FTYPE* delta, FTYPE* dEdw, FTYPE* variables);
    virtual void updateMany(FTYPE* weights, FTYPE* deltas, FTYPE* dEdw, FTYPE* variables, int count);
    virtual void setParameters(const FTYPE* params);
    virtual void getParameters(FTYPE* params) const;
    virtual void initVariables(FTYPE* variables) const;
    
    virtual UpdateFunction* clone() const;

    
    enum { NUM_PARAMS = 3 };  ///< number of values read from params
    /** params: first step, largest step, weight decay. */
    RPROP(FTYPE* params);
  protected:
    FTYPE delta0;
    FTYPE deltaMax;
    FTYPE weightDecay;
  };
  
  
  /** Implements Kingma's and Ba's Adam. Unlike RProp it also works with
   * mini-batches (see numMiniBatches of Net::train). */
  class ADAM : public UpdateFunction {
  public:
    virtual void operator() (FTYPE* weight, FTYPE* delta, FTYPE* dEdw, FTYPE* variables);
    virtual void updateMany(FTYPE* weights, FTYPE* deltas, FTYPE* dEdw, FTYPE* variables, int count);
    virtual void setParameters(const FTYPE* params);
    virtual void getParameters(FTYPE* params) const;
    virtual void initVariables(FTYPE* variables) const;

    virtual UpdateFunction* clone() const;

    /** params: learning rate, beta1, beta2, epsilon. A zero selects the
     * usual value: 0.001, 0.9, 0.999 and 1e-8. */
    enum { NUM_PARAMS = 4 };  ///< number of values read from params
    ADAM(FTYPE* params);
  protected:
    FTYPE rate;
    FTYPE beta1;
    FTYPE beta2;
    FTYPE epsilon;
  };


  /** Leaves the weights as they are and only clears the derivatives summed 
   * for them. A layer that is given this update function is held: errors
   * still pass through it backwards, but it does not learn. Used by 
   * DeepAutoEncoder::incrementalTrain while new layers warm up. A layer learns
   * again once it is given another update function. */
  class HOLD : public UpdateFunction {
  public:
    HOLD();
    virtual void operator() (FTYPE* weight, FTYPE* delta, FTYPE* dEdw, FTYPE* variables);
    virtual void updateMany(FTYPE* weights, FTYPE* deltas, FTYPE* dEdw, FTYPE* variables, int count);
    virtual void setParameters(const FTYPE*) {}       ///< it has no parameters
    virtual void getParameters(FTYPE*) const {}       ///< it has no parameters
    virtual void initVariables(FTYPE* variables) const;
    virtual UpdateFunction* clone() const;
  };


  /** Abstract base class of all error functions. This allows NPP2 to use
   * different error functions in its net class. You can easily add your
   * own error function by deriving from this class. */
  class ErrorFunction {
  public:
    /** given an output value and a target value, return the error. */
    virtual FTYPE error(FTYPE output, FTYPE target) const=0;
    /** given an output value and a target value, return dedo. */
    virtual FTYPE deriv(FTYPE output, FTYPE target) const=0;
    /** the same for all count outputs of a pattern at once: adds their errors
     * to total, one after the other, and writes the derivatives to dedo,
     * unless dedo is 0. One call per pattern instead of two per output. The
     * error functions of N++2 implement it without further virtual calls.
     * The default calls error and deriv for each output. */
    virtual void pattern(const FTYPE* output, const FTYPE* target, FTYPE* dedo, int count, double& total) const;
    
    virtual ~ErrorFunction() {}
  };
  
  /** The basic error type used in most cases. */
  class SquaredError : public ErrorFunction {
  public:
    virtual FTYPE error(FTYPE output, FTYPE target) const;
    virtual FTYPE deriv(FTYPE output, FTYPE target) const;    
    virtual void pattern(const FTYPE* output, const FTYPE* target, FTYPE* dedo, int count, double& total) const;
  };

  /** The squared error as one shared object: what Net::train and Net::test
   * use when no error function is named. Nothing to free. (They used to
   * create a new one with every call and never freed it.) */
  const ErrorFunction* squaredError();

  /** Error function that is better suited for classification (0 / 1). */
  class UnimodalCrossEntropy : public ErrorFunction {
  public:
    virtual FTYPE error(FTYPE output, FTYPE target) const;
    virtual FTYPE deriv(FTYPE output, FTYPE target) const;    
    virtual void pattern(const FTYPE* output, const FTYPE* target, FTYPE* dedo, int count, double& total) const;
  };
  
  /** Error function that is better suited for classification (0 / 1). */
  class MultimodalCrossEntropy : public ErrorFunction {
  public:
    virtual FTYPE error(FTYPE output, FTYPE target) const;
    virtual FTYPE deriv(FTYPE output, FTYPE target) const;    
    virtual void pattern(const FTYPE* output, const FTYPE* target, FTYPE* dedo, int count, double& total) const;
  };
  
}

#endif

