#                                     ,,    ,,                                                                  ,,                                                                           
#              `7MMF'  `7MMF'       `7MM  `7MM               `7MN.   `7MF'                                    `7MM      `7MN.   `7MF'         mm                                   `7MM      
#                MM      MM           MM    MM                 MMN.    M                                        MM        MMN.    M           MM                                     MM      
# M******A'      MM      MM  .gP"Ya   MM    MM  ,pW"Wq.        M YMb   M  .gP"Ya `7MM  `7MM  `7Mb,od8 ,6"Yb.    MM        M YMb   M  .gP"Ya mmMMmm `7M'    ,A    `MF',pW"Wq.`7Mb,od8 MM  ,MP'
# Y     A'       MMmmmmmmMM ,M'   Yb  MM    MM 6W'   `Wb       M  `MN. M ,M'   Yb  MM    MM    MM' "'8)   MM    MM        M  `MN. M ,M'   Yb  MM     VA   ,VAA   ,V 6W'   `Wb MM' "' MM ;Y   
#      A'        MM      MM 8M""""""  MM    MM 8M     M8       M   `MM.M 8M""""""  MM    MM    MM     ,pm9MM    MM        M   `MM.M 8M""""""  MM      VA ,V  VA ,V  8M     M8 MM     MM;Mm   
#     A',,       MM      MM YM.    ,  MM    MM YA.   ,A9       M     YMM YM.    ,  MM    MM    MM    8M   MM    MM        M     YMM YM.    ,  MM       VVV    VVV   YA.   ,A9 MM     MM `Mb. 
#    A' db     .JMML.  .JMML.`Mbmmd'.JMML..JMML.`Ybmd9'      .JML.    YM  `Mbmmd'  `Mbod"YML..JMML.  `Moo9^Yo..JMML.    .JML.    YM  `Mbmmd'  `Mbmo     W      W     `Ybmd9'.JMML. .JMML. YA.
#   A' After Part 1, we have a minimal numerical linear algebra.                                                                                                                                                                    
#  A'  After reading Files 1 and 2,
#                    Files 3, 4 and 5,
#                    File 6, 
# **********************************************************************************************************************
#                                               borscht (Literary Source)
#                                              Part 2: From Numerical Linear Algebra Library
# Part 1                                                 to Deep Learning Framework
# <-- File 6. Abstracted Accelerated Tensor    -- File 7. Hello Neural Network --             File 8. Hello Autograd -->
#             6A. Allocator, Storage                   7A. nn/module
#             6B. Dispatcher, Iterator                 7B. nn/functional.py
#
#

# **********************************************************************************************************************

# In Part 2, we are going to build off from the numerical linear algebra library implemented in Part 1
# turning it into a deep learning framework that can run the training and inference loops
# of all model architecture's explored during the Age of Research 2012-2019
# in the ./models literary source (root directory, sibling to ./borscht).
# -> This covers vanilla feedforward connections, recurrence, convolutions, and attention,
#    culiminating in attention only with nanogpt's transformer model

# While reading Part 2 of borscht's literary source, it's OK to not have a full understanding or memory of these inductive biases.
# You can flip back and forth between the two literary sources on an as-needed basis.
# —In fact, you can command click definitions *from* ./models and be directed to the relevant definition in ./borscht
# If you want more motivation via visualizations, figures, and prose, you can also refer to Chapter 3 on an as-needed basis.
#   Chapter 3. Self-Supervised Sequence Modeling with Deep Network
#     Chapter 3.1 Learning Static Representations with Feedforward
#     Chapter 3.2 Learning Long Sequences and Dependencies with Recurrence and Convolutions
#     Chapter 3.3 Learning Dynamic Representations with Attention

# However, the one recommend pre-requiste for reading Part 2 of borscht's literary source is
# familiarity with the elements of continuous mathematics — that is, probability theory, linear algebra, and vector calculus.
#              and the art of differentiable programming (specifying an architecture with linear algebra, scoring it’s parameters with a probabilistic measure, and optimizing such measure with calculus)
# If you want to revisit your foundation in the mathematics for machine learning, see
#   Chapter 1. Self-Supervised Sequence Learning with Single-Layer Networks
#     Chapter 1.1 From Certain to Uncertain Knowledge
#     Chapter 1.2 Next Token Prediction is Classification and Compression
#     Chapter 1.3 Parameterizing Classification with Discriminant Functions
#     Chapter 1.4 Parameterizing Classification with Probabilistic Discriminants

# Now that we have implemented the borscht.Tensor with Part 1, we will now follow the comments in File 1. Hello Borscht (__init__.py)
# and abstract it's semantics "upwards" by adding neural network primitives and optimizers
# as well as deepen it's semantics "downwards" by accelerating the evaluation of it's operations referred to as the "forward pass"
#                                                 and adding automatic differentiation referred to as the "backward pass"

# Are you ready to begin?

                                                                                                                                                          

from ..tensor_autograd import Tensor3
from . import functional
from .module import Module, Linear                                                                                                                                                       

# Linear
# ReLu()
# cross_entropy()
# softmax
# sdpa