<div class="holo">
<div class="holo-card">
<img src="./assets/galileo.webp" alt="" width="1226" height="1283" loading="lazy">
<div class="holo-shine"></div>
<div class="holo-glare"></div>
</div>
</div>

<small>*Frontispiece to Galileo's Dialogue Concerning the Two Chief World Systems (Stefano della Bella 1632)*</small>

<div class="mobile-only">

> You are viewing this on a mobile device, but <span class="smallcaps">SITP</span> is best viewed on a desktop — the book includes various multimedia lecture videos, visualizers, any tufte-style sidenotes with many external hyperlinks to other resources.

</div>

<div class="epigraph">

Philosophy is written in that great book which ever lies before our eyes—I mean the Universe—but we cannot understand it if we do not learn the language and grasp the symbols in which it is written. This book is written in the mathematical language, and the symbols are triangles, circles, and other geometrical figures without whose help it is impossible to comprehend a single word of it, without which one wanders in vain through a dark labyrinth.

<span class="epigraph-source">Galileo Galilei</span>

</div>


<!-- <img class="owl" src="./assets/owl.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> -->

<div class="dropcap">

Although separated by over 2000 years, programmers of Silicon Valley face a daunting task
from the cosmos no different to the one encountered by the mathematicians of Ancient Greece.
That is, during this critical moment for action — known to the Greeks as kairos (καιρός) —
they must climb back down from their current pitch and backtrack to the beginner's mind they once had. This will allow them to contribute towards the new approach of augmenting and amplifying human intelligence that is currently taking it's course.


</div>

No different from learning another mathematical or programming language, they must transition from
their *finitely discrete structures* and *deterministic procedures* they have grown acustomed to
and make the transition to the *infintely continuous structures* and *stochastic procedures*.
Back then, ancient greek mathematicians were only comfortable with the finiteness of natural numbers like $1$, $2$, and $3$,
and had to grapple with the infinite nature of the real numbers such as $\sqrt{2}$, $\pi$, and $e$.
Similarly, the programmers of today are being asked to transition from programming algorithms of *sets, maps, lists, trees, and graphs* on serial machines
to optimizing the distributions of *scalars, vectors, matrices, tensors, and neural networks* on massively parallel machines.

Ancient Greek mathematicians are not the only ones that Silicon Valley programmer's must emulate.
There is another group — the physicists of Göttingen,
whom, even after changing *what* kind of tools they used to describe reality, also had to change *how* they were using such tools.
Rather than explicitly formulate (or in our speak program) the phenomena of reality as a white-box process
such as *gravity*, *force*, *momentum*,
they implicitly formulated functions that they believed nature as a black-box process optimized.
These functions are *entropy*, *enthalpy*, and *energy*.
Similarly, once programmers become comfortable with the vagaries of probability theory, linear algebra, and vector calculus,
they must also realize how specifying the *data*, *architecture*, and *loss function* are the only tasks required for an artificial intelligence researcher.
The "implementation" is now carried out by Natura herself, just like human intelligence, creating a sort of biological neuroscience *for* mechanistically reverse engineering artificial intelligence.

More coloquially, programmers interested in the deep learning approach to artificial intelligence must make the transition
from **software 1.0**<span class="defnote">**software 1.0**</span>
to **software 2.0**<span class="defnote">**software 2.0**</span> <span class="sidenote-number"></span><span class="sidenote">*See [(Karpathy 2017)](https://karpathy.medium.com/software-2-0-a64152b37c35)*</span>,
a distinction used to differentiate the classical act of programming software line by line,
and the newer approach of programming software by feeding a dataset to a neural net architecture that has a goal, and searching the space of programs with compute.
How to exactly program with this approach will take the remainder of this book to explain.

While software 2.0 has increased the intelligence and autonomy of our devices throughout the second decade of the 21st century
— for instance, language understanding with <span class="smallcaps">Google Translate</span>, vision understanding with <span class="smallcaps">Tesla Autopilot</span> —
it wasn't until the end of 2022 where <span class="smallcaps">ChatGPT</span> was released to the world, marking the beginning
of **software 3.0**<span class="defnote">**software 3.0**</span>
<span class="sidenote-number"></span><span class="sidenote">*See [(Karpathy 2025)](https://www.youtube.com/watch?v=LCEmiRjPEtQ), [(Fisler et al., 2026)](https://cs.brown.edu/people/sk/Publications/Papers/Published/fkl-teach-nov-agentic-ai-era/) and [(Fisler et al., 2027)](https://cs.brown.edu/people/sk/Publications/Papers/Published/fkl-account-agentic-genai-coding/).*</span>,
enabling the activity of programming with none other than the English language.

What may be surprising to realize is that artificial intelligence like <span class="smallcaps">ChatGPT</span> is "just" another computer program.
However, rather than being implemented in a language like <span class="smallcaps">C++</span>, <span class="smallcaps">JAVA</span>, or <span class="smallcaps">JAVASCRIPT</span>, it's implemented in <span class="smallcaps">PyTorch</span>,
a software 2.0 programming language centered around `torch.Tensor`, a multidimensional array humbly embedded within a Python package. Consider the following excerpt adapted from The Structure and Interpretation of Computer Programs:

> We are about to study the idea of a computational process. Computational processes are abstract beings that inhabit computers. As they evolve, processes manipulate other abstract things called data. The evolution of a process is directed by a pattern of ~~rules called a program~~ <a href="">*parameters called a model*</a>. People ~~create programs~~ <a href="">*train models*</a> to direct processes. In effect, we conjure the spirits of the computer with our spells.<br><br>
A computational process is indeed much like a sorcerer's idea of a spirit. It cannot be seen or touched. It is not composed of matter at all. However, it is very real. It can perform intellectual work. It can answer questions. It can affect the world by disbursing money at a bank or by controlling a robot arm in a factory. The ~~programs~~ <a href="">*models*</a> we use to conjure processes are like a sorcerer's spells. They are carefully ~~composed~~ <a href="">*recovered*</a> from ~~symbolic~~ <a href="">*numerical*</a> expressions in arcane and ~~esoteric~~ <a href="">*parallel*</a> programming languages that prescribe the ~~tasks~~ <a href="">*losses*</a> we want our processes to ~~perform~~ <a href="">*minimize*</a>.<br><br>
> <small>The Structure and Interpretation of Computer Programs [Chapter 1: Building Abstractions with Procedures](https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/6515/sicp.zip/full-text/book/book-Z-H-9.html#%_chap_1)</small>

So in this whimsical whirlwind tour dubbed **The Structure and Interpretation of Tensor Programs** (<span class="smallcaps">SITP</span>), we embark on a quest to build from scratch (line by line, using "manual" software 1.0)
our own deep neural network like ChatGPT by implementing [`nanochat`](http://github.com/karpathy/nanochat)
and our own deep learning framework like `torch` by implementing <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht`](https://github.com/j4orz/borscht).
Throughout our journey, we'll be making references to the code blocks found in
[The Little Learner (Friedman and Mendhekar)](https://www.thelittlelearner.com/) by their page and frame (i.e Learner 26:25 means page 26, frame 25),
which provides a Socratic approach to deep learning with the Scheme programming
language<span class="sidenote-number"></span><span class="sidenote">*Scheme is in fact a very simple language: "All of the formal properties can be covered in an hour, like the rules of chess. Afer a short time we forget about syntactic details of the language (because there are none) and get on with the real issues—figuring out what we want to compute."<br>— The Structure and Interpretation of Computer Programs*</span>
for the purpose of illustrating how the essence of mathematical concepts (namely the <span class="mod">Tensor</span> and <span class="mod">Network</span>) transcend the foibles of any particular programming language.
Then, once we've understood the essence of large language models and deep learning frameworks,
we'll accelerate our development via agents using "automatic" software 3.0.


Whether you're an eager high school student, a rising college student, or a battle-tested industrial programmer,
<span class="smallcaps">SITP</span> has been meticulously designed so that the only prerequisite required
is a basic familiarity with the elements of programming, and high school algebra.
Any additional experience is helpful, not mandatory.
If you'd like to revisit your programming fundamentals however, we recommend [A Data-Centric Introduction to Computing (Fisler et al. 2025)](https://dcic-world.org/) (<span class="smallcaps">DCIC</span>) — an excellent introduction to computing with a focus on data science<span class="sidenote-number"></span><span class="sidenote">*See [(Krishnamurthi and Fisler 2020)](https://cs.brown.edu/people/sk/Publications/Papers/Published/kf-data-centric/)*</span>. It starts at the table data structure (the `torch.Tensor` in disguise) with the <span class="smallcaps">Pyret</span> teaching language, and smoothly graduates learners to <span class="smallcaps">Python</span>,
the starting programming language of our adventure herein.

<div id="first-rabbit-hole">
So with that all said, go on young hacker. Venture forth!<br>
Down the rabbit hole we go.<br>
</div>


<h2 id="table-of-contents"><a class="header" href="#table-of-contents">Table of Contents</a><span class="sidenote-number"></span><span class="sidenote"><em>Following the "Books as Software" philosophy <a href="https://cs.brown.edu/people/sk/Memos/Books-as-Software/">(Krishnamurthi 2006)</a>, the order is programmable according to your reading preference. The recommended order however is the interleaved one as it helps with concreteness fading. See <a href="https://link.springer.com/article/10.1007/s10648-014-9249-3">(Fyfe et al., 2014)</a></em></span></h2>

<div class="order-toggle" role="group" aria-label="Chapter order">
<button type="button" data-order="interleaved" aria-pressed="true">
<span class="order-name">Interleaved (Recommended)</span>
<span class="order-line">Architecture and systems alternate.</span>
</button>
<button type="button" data-order="blocked" aria-pressed="false">
<span class="order-name">Blocked</span>
<span class="order-line">All architecture, then systems.</span>
</button>
</div>

<div class="toc toc-root">

- [0. From Software 1.0 to Software 2.0](#0-from-software-10-to-software-20)
- [1. Sequence Learning with Single-Layer Networks](#1-sequence-learning-with-single-layer-networks)
  - [1.1 From Deterministic to Stochastic Logic](#11-from-deterministic-to-stochastic-logic)
    - [1.1.1 From Variables to Random Variables](#111-from-variables-to-random-variables)
    - [1.1.2 Probability as Array Programming](#112-probability-as-array-programming)
    - [1.1.3 The Joint and Marginal with Tensor Broadcasting](#113-the-joint-and-marginal-with-tensor-broadcasting)
    - [1.1.4 The Inference of Conditional with Chain Rule and Independance](#114-the-inference-of-conditional-with-chain-rule-and-independance)
    - [1.1.5 Summary](#115-summary)
  - [1.2 Next Token Prediction is Classification and Compression](#12-next-token-prediction-is-classification-and-compression)
    - [1.2.1 The Estimation of Software 2.0 with Stochastic Matrices](#121-the-estimation-of-software-20-with-stochastic-matrices)
    - [1.2.2 Estimating the Counts of Markov Biased Conditionals](#122-estimating-the-counts-of-markov-biased-conditionals)
    - [1.2.3 The Scoring of Software 2.0 with Entropy](#123-the-scoring-of-software-20-with-entropy)
    - [1.2.4 Summary](#124-summary)
  - [1.3 From Discrete to Dimensional Data](#13-from-discrete-to-dimensional-data)
    - [1.3.1 Parameter Estimation and Design Recipe of Software 2.0](#131-parameter-estimation-and-design-recipe-of-software-20)
    - [1.3.2 The Parameterization of Software 2.0 with Linear Decision Boundaries](#132-the-parameterization-of-software-20-with-linear-decision-boundaries)
    - [1.3.3 The Scoring of Software 2.0 with Least Squares](#133-the-scoring-of-software-20-with-least-squares)
    - [1.3.4 Linear Algebra and Analytic Geometry as Array Programming](#134-linear-algebra-and-analytic-geometry-as-array-programming)
    - [1.3.5 The Optimization of Software 2.0 with Gaussian Elimination](#135-the-optimization-of-software-20-with-gaussian-elimination)
    - [1.3.6 Evaluation with Bias Variance Tradeoff]()
    - [1.3.7 Summary]()
  - [1.4 From Exact to Approximate Solutions](#14-from-exact-to-approximate-solutions)
    - [1.4.1 Perceptron Redux with Discriminative Probabilistic Models](#141-perceptron-redux-with-discriminative-probabilistic-models)
    - [1.4.2 Perceptron Redux Two with Generative Probabilistic Models](#142-perceptron-redux-two-with-generative-probabilistic-models)
- [Intermezzo One: The Language of Continuous  Mathematics](#intermezzo-one-the-language-of-dimension-and-stochasticity)
  - [I1.1 Real Functions and their Approximations]()
    - [I2.1 Sequences]()
    - [I2.2 Limits of Sequences]()
    - [I2.3 Derivatives as Limits and Operators]() <!-- limits of functions, linear operators -->
  - [I1.2 Vector Spaces and their Linear Transformations]()
    - [I1.2.1 Vector Spaces over Fields]()
    - [I1.2.2 Linear Combinations and Bases]()
    - [I1.2.3 Linear Maps and Matrices]()
  - [I1.3 Probability Spaces and their Distributions]()
- [2. The Parallelized Multidimensional Array](#2-the-parallelized-multidimensional-array)
  - [2.1 From Logical Shapes to Physical Storages](#21-from-logical-shapes-to-physical-storages)
    - [2.1.1 Naming Tensors](#211-naming-tensors)
    - [2.1.2 Constructing Tensors](#212-constructing-tensors)
    - [2.1.3 Reading Tensors](#213-reading-tensors)
    - [2.1.4 Updating Tensors](#214-updating-tensors)
    - [2.1.5 Testing Tensors](#215-testing-tensors)
  - [2.2 Accelerating Matrix Multiplication on Multi Core Processors](#22-accelerating-matrix-multiplication-on-multi-core-processors)
    - [2.2.1 From Stateless Substitution to Stateful Environments](#221-from-stateless-substitution-to-stateful-environments)
    - [2.2.2 From Analytically Analyzing Growth to Empirically Measuring Time](#222-from-analytically-analyzing-growth-to-empirically-measuring-time)
    - [2.2.3 From Virtual Machines to Physical Machines](#223-from-virtual-machines-to-physical-machines)
    - [2.2.4 From Managed Python to Native C (CPython API)](#224-from-managed-python-to-native-c-cpython-api)
    - [2.2.5 From Native C to Native Rust (Rust FFI)](#225-from-native-c-to-native-rust-rust-ffi)
    - [2.2.6 From Python to Rust](#226-from-python-to-rust)
    - [2.2.7 From Virtual RAM to Physical Machine Memory Hierarchies](#227-from-virtual-ram-to-physical-machine-memory-hierarchies)
  - [2.3 From Multiplying to Decomposing Matrices](#23-from-multiplying-to-decomposing-matrices)
- <a>3. Self-Supervised Sequence Modeling with Deep Networks</a>
  - <a>3.1 Learning Static Representations with Feedforward</a>
    - <a>3.1.1 From Feature Engineering to Representation Learning</a>
    - <a>3.1.2 From Universal Computation to Universal Approximation</a>
    - <a>3.1.3 From Direct to Iterative Optimization</a> <!-- tangents, gradients, and jacobians (jvp, vjp?) -->
    - <a>3.1.4 First Order Optimization</a> <!-- steepest descent, gradient descent -->
    - <a>3.1.5 Second Order Optimization</a> <!-- Newton's Method, gauss newton method -->
    - <a>3.1.6 Momentum</a>
    - <a>3.1.7 Weight Decay</a>
    - <a>3.1.8 Initialization</a>
  - <a>3.2 Learning Long Sequences and Dependencies with Recurrence and Convolutions</a>
  - <a>3.3 Learning Dynamic Representations with Attention</a>
    - <a>3.5.1 Transformers Architecture Overview</a>
    - <a>3.5.2 Embedding $W_{E}$ and Unembedding $W_{U}$</a>
    - <a>3.5.3 Attention: Keys $W_{K}$, Queries $W_{Q}$, and Values $W_{V}$</a>
    - <a>3.5.4 FFN: Up and Down Projections</a>
    - <a>3.5.4 Final Output</a>
    - <a>3.5.5 Loss Function with Cross Entropy</a>
    - <a>3.5.6 Optimization with Stochastic Gradient Descent</a>
    - <a>3.6 Double Descent</a>
- <a>4. The Engine of Automatic Differentiation</a>
  - <a>4.1 Automatic Differentiation with Backpropagation</a>
    - <a>4.1.1 Forward Mode with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.forward()`</a>
    - <a>4.1.2 Backward Mode with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.backward()`</a>
    - <a>4.1.3 Stochastic Gradient Descent with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.optim.sgd()`</a>
    - <a>4.1.4 Adam with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.optim.adamw()`</a>
  - <a>4.2 Gradient-Based Optimization</a>
    - <a>4.2.1 Representing Models with `Graph<`<img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor>`</a>
    - <a>4.2.2 Implementing Forward Pass for <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn.Embedding()`</a>
    - <a>4.2.3 Implementing Forward Pass for <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn.Linear()`</a>
    - <a>4.2.4 Implementing Forward Pass for <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn.Tanh()`</a>
  - <a>4.3 From Multi Core to Many Core Processors</a>
- <a>5. Scaling Parrots to Assistants, Reasoners, and Agents</a>
  - <a>5.1 Pre-training Parrots with Large Language Models</a>
    - <a>5.1.1 Scaling Laws</a>
    - <a>5.1.2 Architecture with Mixture of Experts</a>
    - <a>5.1.3 Optimizer with Muon</a>
    - <a>5.1.4 Hyperparameters with $μ$P</a>
  - <a>5.2 Mid-training Assistants with Reinforcement Learning with Human Feedback</a>
  - <a>5.3 Post-training Reasoners with Reinforcement Learning with Verifiable Rewards</a>
  - <a>5.4 LLM Zoo</a>
    - <a>5.4.1 Llama</a>
    - <a>5.4.2 Whale</a>
    - <a>5.4.3 Nemo</a>
    - <a>5.4.4 Marin</a>
- <a>Intermezzo Two: The Language of Tensor Programs</a>
- <a>6. Tensor Kernels, Compilers, and Runtimes</a>
  - <a>6.1 From CUDA Rust to CuteDSL</a>
  - <a>6.2 Accelerating Attention</a>
  - <a>6.3 From `sm80` (Ampere) to `sm90` (Hopper)</a>
    - <a>6.3.1 Matrix Multiplication</a>
    - <a>6.3.2 Attention</a>
  - <a>6.4 From `sm90` (Hopper) to `sm100` Blackwell</a>
    - <a>6.4.1 Matrix Multiplication</a>
    - <a>6.4.2 Attention</a>
  - <a>6.3 Tensor Compiler</a>
  - <a>6.4 Tensor Runtime</a>

</div>

<!-- Chapter order. Each `order-unit` marker starts a block of the page, running
     to the next marker, that the Interleaved/Blocked toggle under the Table of
     Contents can move. Blocked keeps every block in its written order except
     the `data-track="systems"` chapters, which move behind the rest, and
     renumbers the `data-chapter` blocks in reading order. See theme/js/order.js. -->

<div class="order-unit" data-chapter="0"></div>

## 0. From Software 1.0 to Software 2.0

<div class="dropcap">

Although any sufficiently advanced technology is indistinguishable from
magic,
the gifts that the information revolution brought forth to humanity at their essence, all have *simple* explanations.
The digital computer can be described as 1s and 0s,
the intergalactic computer network as an information highway,
and the cloud as computers in the sky.
Building off such presents, the intelligence revolution adds many which them too have simple explanations.
Assistants are language models trained with thumbs up or thumbs down,
reasoners as models that produce long chains of thought before answering,
and agents as models which have access to tools.
This magic is continuing to grow as people are even composing agents together into swarms,
but the key technology that underlies everything is the *language model*, which itself is "simply" a next-token predictor.
That is, given some user prompt as input,
it generates an answer by repeatedly producing a probability distribution over the next word,
sampling a word, and appending such word to the input.
By the end of our adventure, we will come to internalize this quite deeply.

</div>

While <span class="smallcaps">ChatGPT</span>, <span class="smallcaps">Claude</span> and friends are relatively new to our cosmos,
the idea of generating sentences with next token prediction is surprisingly not,
dating back to the work of Andrey Andreyevich Markov in 1913, and Claude Shannon in 1948 shortly after.
So why is humanity's tech tree late to such technology? Why has the discipline only bore fruit in the 20th century rather than the 19th? For two reasons, which we can understand as hurdles the discipline had to overcome.

The first hurdle that had to be overcome was a change in mindset from what is known as **symbolist**<span class="defnote">**symbolist**</span> methods to **connectionist**<span class="defnote">**connectionist**</span> methods.
What do these terms mean?

Once the the first hurdle was passed, the second one was finding the right neural network **architecture**<span class="defnote">**architecture**</span>
that could be expressed on parallelizable **compute**<span class="defnote">**compute**</span>, thus enabling feeding the entire Internet **data**<span class="defnote">**data**</span> to the neural net.

(McCarthy, Minsky, Newell, and Simon)
(Markov, McCulloch, Pitts, Rosenblatt, Shannon and Solomonoff)





Philosophically, because of the eternal tension between the **discrete**<span class="defnote">**discrete**</span> and **continuous**<span class="defnote">**continuous**</span> methods in describing our reality.
Programmers were reluctant to use stochastic and infinitely continuous descriptions of reality

In [Chapter 1. Sequence Learning with Single-Layer Networks](#1-self-supervised-sequence-learning-with-single-layer-networks)
we introduce the goal or evaluation of next-token prediction and train our first architectures with linear models which correspond to a single layer of a neural net.
This is followed by [Chapter 2. The Parallelized Multidimensional Array](#2-the-parallelized-multidimensional-array) where we start the implementation of our deep learning system <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`.


favoring those that were logical and finitely discrete.
However, ... like a physicist position of every particle in a vacuum,
even with a set of initial equations for position and momentum with equations for
change, **describing reality with too many parts to count**<span class="defnote">**bitter lesson**</span>.
This created the need for statistical mechanics, describing particles with **probability distributions**<span class="defnote">**probability distributions**</span>.

Practically, it's because of the fossil-fuel like subsidy of **data**<span class="defnote">**data**</span> provided by the aforementioned intergalactic computer network we call the web,
which can be processed efficiently by a neural network **architecture**<span class="defnote">**architecture**</span> called transformer
using the **compute**<span class="defnote">**compute**</span> provided by massively parallel processors originally designed for video games we call graphic processing units (henceforth GPUs).
Feeding the entire Internet to these models which have billions and trillions of parameters is why
why <span class="smallcaps">ChatGPT</span> and <span class="smallcaps">Claude</span> are referred to as **large language models**<span class="defnote">**large language model**</span>.

Then, in [Chapter 3. Self-Supervised Sequence Learning with Deep Networks](),
we deepen our understanding of architecture by transitioning from linear models corresponding to single layer networks to non-linear models of multi layer networks,
followed by [Chapter 4. The Engine of Automatic Differentiation]()
where we evolve the implementation of <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` to support automatic differentiation on gpu-accelerated neural network primitives.
Finally, in [Chapter 5. Scaling Parrots to Assistants, Reasoners, and Agents](#5-scaling-parrots-to-assistants-reasoners-and-agents) and [Chapter 6. Tensor Kernels, Compilers, and Runtimes](#6-tensor-kernels-compilers-and-runtimes) (expand).

<br>

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/LPZh9BOjkQs?si=FAZSTr1_zkFeSuOf"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

<small>*Large Language Models explained briefly (3Blue1Brown 2024)*</small>

Large language models are trained using methods from the discipline of deep learning,
which in turn, are based in the statistical machine learning approach to artificial intelligence.
This means, in order to produce such a probability distribution over possible next words,
ChatGPT, Claude and others use mathematical machinery from
the areas of probability theory (clearly), linear algebra, and calculus.

That is, the **testing**<span class="defnote">**testing**</span> resulting from the evaluation of next-token prediction is stated using the **stochasticity**<span class="defnote">**stochasticity**</span> of probability theory;
the **specification**<span class="defnote">**specification**</span> of an architecture's parameterized inductive bias is stated using the **dimensionality**<span class="defnote">**dimensionality**</span> of linear algebra rather than the discreteness of combinatorics;
the **implementation**<span class="defnote">**implementation**</span> of an architecture's realized parameters is iteratively **optimized**<span class="defnote">**optimized**</span> using the approximation of differential calculus rather than the control flow of structured programming;
and the **computation**<span class="defnote">**computation**</span> that carries out such an optimization is speed of light acceleration using the rooflines of processor pipelines and memory hierarchies rather than the more abstract cost model of worst case complexity.
Put shortly, software 2.0 is built by programming continuous mathematics on highly parallelized and distributed machines
— how to exactly program with this new approach will take the remainder of the book to iteratively deepen our understanding of **evals**<span class="defnote">**evals**</span>, **architecture**<span class="defnote">**architecture**</span>, **optimizers**<span class="defnote">**optimizers**</span>, and **systems**<span class="defnote">**systems**</span> throughout <span class="smallcaps">SITP</span>.

| 1.0 goal | 1.0 method | 2.0 goal | 2.0 method |
|---|---|---|---|
| testing | deterministic unit tests | evaluation | benchmarks |
| specification | sets, maps, lists, trees, and graphs with discreteness of combinatorics  | architecture | parameterized inductive biases with stochasticity of probability theory, compression of information theory, dimensionality of linear algebra |
| implementation | conditionals, functions with control flow of structured programming | optimizers | iterative solvers with approximation of differential calculus |
| computation | asymptotics of serial processors | systems | speed of light acceleration with rooflines of parallel processors |

<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

<div class="order-unit" data-chapter="1" data-track="architecture"></div>

## 1. Sequence Learning with Single-Layer Networks

> In which we transition from the deterministic and discretely finite software 1.0 of the symbolists to the stochastic and infinitely continuous software 2.0 of the connectionists, effectively rediscovering the pre-history of deep learning spanning from 1948 to 2003. We train our first language models using the deep learning framework <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`. In [Chapter 2](#2-the-parallelized-multidimensional-array), we will implement <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` itself. 

### 1.1 From Deterministic to Stochastic Logic
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#table-of-contents) [§1.2 $\rightarrow$](#12-next-token-prediction-is-classification-and-compression)</small>

> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> In which we have our first encounter with language modeling via <span class="smallcaps">GPT-2</span>'s next-token prediction, and the primary elements of probability theory used — random variables, their distributions which are represented with their computational counterpart of the multidimensional array — define the conditional as the joint over the marginal using <span class="mod">Tensor</span> reductions and broadcasting, followed by deriving the chain rule. <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor`. <br style="clear: both;">

<div class="toc">

- [1.1 From Deterministic to Stochastic Logic](#11-from-deterministic-to-stochastic-logic)
  - [1.1.1 From Variables to Random Variables](#111-from-variables-to-random-variables)
  - [1.1.2 Probability as Array Programming](#112-probability-as-array-programming)
  - [1.1.3 The Joint and Marginal with Tensor Broadcasting](#113-the-joint-and-marginal-with-tensor-broadcasting)
  - [1.1.4 The Inference of Conditional with Chain Rule and Independance](#114-the-inference-of-conditional-with-chain-rule-and-independance)
  - [1.1.5 Summary](#115-summary)

</div>

#### 1.1.1 From Variables to Random Variables

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#11-from-deterministic-to-stochastic-logic) [§1.1.2 $\rightarrow$](#112-probability-as-array-programming)</small>

<div class="gpt2-widget" style="
  font-family: var(--mono-font, 'Source Code Pro', monospace);
  font-size: 0.85em;
  background: var(--quote-bg);
  border-radius: 6px;
  padding: 1rem;
  margin: 1.5rem 0;
">
  <div style="opacity:0.5;font-size:0.8em;margin-bottom:0.5rem;user-select:none;">GPT-2 2019 · next-token probabilities · runs in your browser</div>
  <form class="gpt2-form" style="display: flex; gap: 0.5rem;">
    <input class="gpt2-input" type="text" autocomplete="off" value="Hello world, nice to" placeholder="type a prefix…" style="
      flex: 1;
      min-width: 0;
      background: var(--bg);
      color: var(--fg);
      border: 1px solid var(--quote-border, #444);
      border-radius: 4px;
      padding: 0.4rem 0.6rem;
      font: inherit;
      outline: none;
    ">
    <button type="submit" style="
      background: var(--quote-bg);
      color: var(--fg);
      border: 1px solid var(--quote-border, #444);
      border-radius: 4px;
      padding: 0.4rem 0.8rem;
      font: inherit;
      cursor: pointer;
    ">predict</button>
  </form>
  <div class="gpt2-status" style="opacity:0.5;font-size:0.8em;margin:0.6rem 0;">press predict — GPT-2 (~250 MB) downloads on first use, then runs locally</div>
  <div class="gpt2-out"></div>
</div>
<script type="module" src="assets/gpt2/gpt2-widget.js"></script>
<small>Interactive Figure 1.1.1</small>

<div class="dropcap">

Consider the sentence "Hello world, nice to meet you" and feed it into <span class="smallcaps">GPT-2</span> with the words "meet you" missing. Upon clicking the predict button,
<span class="smallcaps">GPT-2</span> produces a <span class="mod">List</span> of real numbers that are approximately represented by floating
points<span class="sidenote-number"></span><span class="sidenote">*We will come to understand floating point numbers more deeply in [Chapter 2. The Parallelized Multidimensional Array](#2-the-parallelized-multidimensional-array).*</span>
between 0 and 1 and sum (or in more highfalutin speak, normalize) to 1.
This <span class="mod">List</span> of numbers is called a **distribution**<span class="defnote" data-refine="distribution">**distribution**</span>,
because it *distributes* truth across a weighted set of values,
where each number models
the **probability**<span class="defnote" data-refine="probability">**probability**</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS109 Probability for Computer Scientists | What is Probability? | Lecture 3](https://www.youtube.com/watch?v=EGgMCE2AgyU&list=PLoROMvodv4rOpr_A7B9SriE_iZmkanvUg&index=4)*</span>, **chance**, **likelihood**, or **belief**
that <span class="smallcaps">GPT-2</span> *assigns* to an **outcome**<span class="defnote">**outcome**</span>, which in the case of language modeling, is the next word. The stochasticity of probability theory along with it's closely related cousin — the compression of information theory — is the first core pillar of continuous mathematics we need to understand to in order transition from software 2.0.
Linear algebra and vector calculus come later!

</div>

<img class="die_matrix_nabla" src="./assets/die_matrix_nabla.webp">


> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **A distribution is a <span class="mod">List</span> of numbers between zero and one *and* sum to one!** <br style="clear: both;">

However, rather than produce a distribution with two outcomes like a coin,
six outcomes like a die, or fifty two outcomes like a deck of cards,
it produces one for $|V|$ outcomes, where $V$ is the set of words in some **vocabulary**<span class="defnote">**vocabulary**</span>.
The size of <span class="smallcaps">GPT-2</span>'s vocabulary is 50257, and the list of probabilities we see
in Interactive Figure 1.1.1 are the top 10 most likely.
To be more precise, because we are passing in an sentence as input,
such a distribution is a **conditional distribution**<span class="defnote" data-refine="conditional-distribution">**conditional distribution**</span>. That is, <span class="smallcaps">GPT-2</span> is producing the distribution of the next word *given* (or conditioned) on the sequence of words passed in as input, and is denoted by

$$p(y\underbrace{|}_{\text{given}}\text{input sentence})$$

where evaluating <span class="smallcaps">GPT-2</span> in Interactive Figure 1.1.1 produces the list $p(y| \text{Hello world, nice to})$.
While the conditional distribution is no doubt central to language modeling
— throughout our journey, we will incrementally explore increasingly expressive languge models that can do a better job at modeling the conditional distribution of language culminating in <span class="smallcaps">GPT-2</span>'s transformer architecture —
we'd like to emphasize that the conditional probability distribution is _the_ central object in probability theory
for the same reason that functions are central in mathematics and computer science, they both maps inputs to outputs.


> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Conditional probability is a distribution<br> of the output random variable given the input random variable!** <br style="clear: both;">

Returning to GPT-2, **language models**<span class="defnote" data-refine="language-models">**language models**</span> are *next-token predictors* modeled by conditional distributions.
More accurately, each number in that list of probabilities
is the chance that <span class="smallcaps">GPT-2</span> assigns a **random variable**<span class="defnote" data-refine="random-variable">**random variable**</span>
taking on a specific outcome.
A random variable is like a deterministic variable in that it can take on values
(in the context of probability theory, we say we call these values *outcomes*),
but rather than being assigned one specific value, it can possibly take on many with a certain degree of chance.
A random variable's distribution then corresponds to an array or list of outcomes which we call a *distribution*
because, to say it once more, it *distributes* the truth or state of the random variable across many outcomes.
However, *unlike* a deterministic variable, a random variable is not something that we explicitly ~~code~~ with our software 2.0 program, rather it's something we *recover*, *estimate*, or *grow*.
The first core pillar of **software 2.0**<span class="defnote" data-refine="software20">**software 2.0**</span> is to generalize deterministic variables to random variables.

In the case of <span class="smallcaps">GPT-2</span>, the conditional distribution $p(y|x^{(1)}, \dots, x^{(t)})$'s random variable is denoted as $Y|X^{(1)}, \dots, X^{(t)}$,
and, to make random variables more explicit, some people denote distributions with their random variables included.
In the case of a conditional distribution over next words, that is<span class="sidenote-number"></span><span class="sidenote">*What's in a notation? Wonder why we use $X^{(i)}=x^{(i)}$ instead of something like $X^{(i)}=x^{(i)}$? Mathematical notation is a somewhat like syntax or code style in that everyone has a slightly different convention. The statistical machine learning community uses the former rather than the latter because the input's and output's will soon be vectors $\mathbf{x}\in \R^{d}$ in which we'd like to reverse the notation $\mathbf{x}_{i}$ as accessing the $i$'th element of $\mathbf{x}$.*</span>

$$p(Y=y|X^{(1)}=x^{(1)}, \dots, X^{(t)}=x^{(t)})$$

However, this brings us to our next point which is that with conditional distributions,
the random variable being conditioned on is actually **no** longer random,
because it is **assumed** that it has already taken on an outcome.
In the case of Interactive Figure 1.1.1, $X^{(0)}=\text{Hello}$, $X^{(1)}=\text{world}$, $X^{(2)}=\text{nice}, X^{(3)}=\text{to}$.
So, with $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$ more generally, there is *no* randomness associated with the history $x^{(1)}, \dots, x^{(t)}$.
Let us print the distribution over the next word that <span class="smallcaps">GPT-2</span> produces given the history $\text{"Hello world, nice to"}$

<div class="full-bleed">

<div class="dual">

{{#nb gpt2_logits.ipynb:1}}

{{#nb gpt2_logits.ipynb:2}}

</div>

</div>

Where the state of $Y|X$ is being spread across 50257 possible outcomes of <span class="smallcaps">GPT-2</span>'s vocabulary.
Each index `i` of the `probs` array corresponds to a value in the token outcomes `tokens[i]`,
with each `probs[i]` corresponding to the chance, or possibility, of the random variable taking on the value `tokens[i]`.
That is, what connects the weighted array `tokens` and the state space `probs` is the index `i`.
It is more accurate then, to describe a **random variable**<span class="defnote" data-refine="random-variable">**random variable**</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS109 | Random Variables and Expectation | Lecture 6](https://www.youtube.com/watch?v=8QCg2ur-3fo&list=PLoROMvodv4rOpr_A7B9SriE_iZmkanvUg&index=6)*</span> as states represented by indices $i \in \N$,
and the type of a distribution $p$ ends up being some function $p: \N \to [0,1]$
that sends states of indices to their probabilities, such that for all $n\in \N, p(n) \ge 0$
and $\sum\limits_{n \in \N}=1$.


> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Random variables are *not* explicitly coded!**<br>**Random variables being conditioned *on* are *no* longer random!**<br>**Random variables generalize deterministic variables!** <br style="clear: both;">

In general, any list of values between 0-1 and normalizes to 1 is a valid distribution.
These properties are referred to as *non-negativity* and *normalization* respectively.
We can validate that `probs` is a valid distribution by verifying that each probability is between 0-1 and the distribution normalizes to
1<span class="sidenote-number"></span><span class="sidenote">*However, since we are only including the top 10 most likely words out of 50256, we've re-normalized `probs` so that the total sum of `probs` is 1. The original sum is 0.8181, with the other 1-0.8181=0.1819 spread across the other 50256-10=50246 unseen words.*</span>.
Moreover, since the space of possible outcomes has size of 50257, the random variable $Y|X$ is said to be
a **discrete random variable**<span class="defnote">**discrete random variable**</span> with a **probability mass function**<span class="defnote">**probability mass function**</span>
as opposed to a **continuous random variable** with a **probability density function**<span class="defnote">**probability density function**</span>.

{{#nb gpt2_logits.ipynb:3}}

<br><br>

#### 1.1.2 Probability as Array Programming

<small class="secnav">[$\leftarrow$ §1.1.1](#111-from-variables-to-random-variables) [$\uparrow$ Table of Contents](#11-from-deterministic-to-stochastic-logic) [§1.1.3 $\rightarrow$](#113-the-joint-and-marginal-with-tensor-broadcasting)</small>

<div  class="dropcap">

Language models are next-token predictors stochastically modeled by a a random variable's conditional probability distribution $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$.
Since the length of GPT-2's vocabulary is 50,256 words, it's subsequent probability distribution can be represented with a list of length 50,256, or rather 10 for the top ten most likely.
However, rather than use a vanilla <span class="mod">List</span> with Python's [`list`](https://docs.python.org/3/tutorial/introduction.html#lists), we use a <span class="mod">Tensor</span> with a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor` instead. A <span class="mod">Tensor</span><span class="defnote" data-refine="tensor">**tensor**</span> is a multidimensional array. For now, intuitively speaking, we can conceptualize this as one flexible array
that can degeneratively represent a flat array, a grid, or a cube without any nested arrays,
in the same way that a general graph can degenerate into an aycyclic graph, tree, and list.

</div>

{{#nb gpt2_logits.ipynb:4}}

The two fundamental properties of a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor`<span class="defnote"><img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">**`borscht.Tensor`**</span>
are it's [`.shape`](https://numpy.org/doc/stable/reference/generated/numpy.shape.html#numpy.shape)<span class="defnote"><img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">**`borscht.Tensor.shape`**</span> and [`.dtype`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.dtype.html)<span class="defnote"><img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">**`borscht.Tensor.dtype`**</span>,
which is a tuple and enum storing the length of the list and the type of floating point number respectively.
In the case of GPT-2's top ten most likely next words in Interactive Figure 1.1.1, they evaluate to `(10,)` and `dtype64` respectively.


<img class="borscht_mascot" src="./assets/borscht_mascot.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Tensors are multi~~dimensional~~nested arrays!** <br style="clear: both;">

When a <span class="mod">Tensor</span> is used to model a <span class="mod">List</span> of numbers or scalars like this,
we call it a <span class="mod">Vector</span>,
leaning in to the same abuse of language (for now, as later refinements will undo such abuse) that Scheme, C++, and Rust carry out with the naming of their list data structure `Vector`,
where a **vector**<span class="defnote" data-refine="vector">**vector**</span> is viewed from the computer-science perspective as a list of numbers with *no* induced geometry. For now, "vector" will just be a fancy term for list, as is visualized by Video Figure 1.1.2:

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/fNk_zzaMoSs?si=4VlGYtMLE2ELVsD0"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

[Vectors | Chapter 1, Essence of linear algebra (3Blue1Brown 2016)](https://youtu.be/fNk_zzaMoSs?si=aYR7qL2UkBDauJtN)<br>
<small>Video Figure 1.1.2</small>

Because a <span class="mod">Tensor</span> is a multidimensional array,
we also call a <span class="mod">Vector</span> — that is a <span class="mod">Tensor</span> whose elements are scalars — a <span class="mod">Tensor</span><sup>1</sup><span class="sidenote-number"></span><span class="sidenote">*Pronounced "tensor one". Thanks, Woldemar Voigt (1850–1919), Gregorio Ricci-Curbastro (1853–1925), Tullio Levi-Civita (1873–1941), and for popularizing, thanks, Albert Einstein (1879–1955).*</span> (Learner 32:10).
Moreover, because a <span class="mod">Tensor</span><sup>1</sup><span class="sidenote-number"></span>
or <span class="mod">Vector</span>'s elements are *real numbers* with support in $\R$,
when denoting the distribution of the top 10 most likely words $p$, we use $\mathbf{p} \in \R^{10}$.
And for the full distribution over 50256 words, $\mathbf{p} \in \R^{50256}$.

<div class="split">
<div class="split-text">

Viewing tensors (and vectors, with tensor ones) as lists is taking the data-oriented perspective — for instance `probs` being some vector $v \in \reals^{10}$.
However, if we squint our eyes and view the `probs` array from a more functional perspective, it is also a function $p: \N \to \reals$<span class="sidenote-number"></span><span class="sidenote">*Also, if we squint our eyes at the hashmap data structure (in Python a `dict`) with the functional perspective, it's a function $map: \text{str} \to T$. In fact, there was a named tensor proposal, [Tensor Considered Harmful (Rush 2019)](https://nlp.seas.harvard.edu/NamedTensor), for treating and viewing tensors more like `dict`s rather than `tuple`s.*</span>.
The notation $\reals^{10}$ can be viewed as a function $f: \{1,\dots,10\} \to \reals$,
or more generally for $\reals^n$, the function $f: \N \to \reals$.
The two notations and objects are equivalent!

</div>
<div class="split-fig">
<img class="vector" src="./assets/vector.webp" alt="">
<small>Figure 1.1.3</small>
</div>
</div>


> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Probability can be viewed as array programming!**<span class="sidenote-number"></span><span class="sidenote">*We will also come to understand how linear algebra can also be viewed as array programming (which is more obvious) but also that of vector and matrix calculus. All continuous mathematics is programmed using the <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor`*</span> <br style="clear: both;">


<!-- Another important attribute is `borscht.Tensor.ndim`<span class="defnote">**`.ndim`**</span>, which is `len(borscht.Tensor.shape)` and reports the rank of an array. Since `probs.ndim` evaluates to 1, it has a rank of 1, or equivalently, is a vector.**row major (todo)**<span class="defnote">**row major (todo)**</span>
**col major (todo)**<span class="defnote">**col major (todo)**</span>
(todo, resulting tensor from `.reshape()` aliases the same underlying storage with different shape and strides. )
(todo rank) -->

<!-- More generally, a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor` with `.shape` of `(V)`,
corresponds to a vector with a support $\mathbf{x} \in \reals^{|V|}$, where $V$ is the vocabulary.
(todo: context-length is dimensionality of $\mathbf{h}$).
For convenience sake, we analyzed the top 10 probabilities with a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor` whose `.shape` was `(10,)`,
which corresponded to a vector $\mathbf{x} \in \reals^{10}$. -->

<!-- 
> <imclass="owl" src="./assets/owl.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Probability can be seen as array programming**! Every valid distribution which is some function $p: \N \to [0,1]$ whose values are between 0 and 1 and normalizes to 1 has a corresponding <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) with `.shape` of `(todo)`. <br style="clear: both;"> -->

<!-- outcomes -> events

- todo **event**<span class="defnote">**event**</span>
- todo **probability of OR**<span class="defnote">**probability of OR**</span>
- todo **sum rule**<span class="defnote">**sum rule**</span>

```python
import numpy as np

# The same <span class="smallcaps">GPT-2</span> output distribution p(w | "Hello world, nice to") from above, top 10 of 50257 words
tokens = ["see", "meet", "hear", "have", "be", "know", "you", "talk", "say", "get"]
probs = np.array([0.3169, 0.1268, 0.1246, 0.1046, 0.0471, 0.0352, 0.0320, 0.0128, 0.0114, 0.0067])

tokens_start_with_h_or_s_and_contains_a_probs = []
for token, prob in zip(tokens, probs):
    stripped = token.strip()
    starts_with_h = stripped.startswith("h")
    starts_with_s = stripped.startswith("s")
    contains_a = "a" in stripped
    if (starts_with_h or starts_with_s) and contains_a:
        tokens_start_with_h_or_s_and_contains_a_probs.append(prob)

prob_starts_with_h_or_s_and_contains_a = sum(tokens_start_with_h_or_s_and_contains_a_probs)

print(f"probability that word starts with letter h: {prob_starts_with_h}")
print(f"probability that word starts with letter s: {prob_starts_with_s}")
print(f"probability that word starts with letter h or s: {prob_starts_with_h + prob_starts_with_s}")
print(f"probability that word starts with letter h or s, and contains letter a: {prob_starts_with_h_or_s_and_contains_a}")

``` -->

So when we ask an LLM a question, it generates a full answer (with many sentences)
word by word by repeating the following loop:

1. evaluating the probability of the next word conditioned on the input
2. selecting (or sampling) a word. halt if the word is the special END word.
3. appending it to the existing text, and evaluating the probability again with the modified input

Now that we understand the basics of language modeling, the trillion dollar question
is how to produce such a conditional distribution $p(y| \mathbf{x})$?
In some sense that's all there is to large language models.

(quiz)

<!-- {{#quiz ../quizzes/prob_mc.toml}}
{{#quiz ../quizzes/borscht_properties_sa.toml}} -->


<br><br>

#### 1.1.3 The Joint and Marginal with Tensor Broadcasting

<small class="secnav">[$\leftarrow$ §1.1.2](#112-probability-as-array-programming) [$\uparrow$ Table of Contents](#11-from-deterministic-to-stochastic-logic) [§1.1.4 $\rightarrow$](#114-the-inference-of-conditional-with-chain-rule-and-independance)</small>

<div class="dropcap">

Conditional probability is defined as the joint over the marginal.
Before we can model language with a random variable's conditional probability distribution $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$
using a <span class="mod">Tensor</span><sup>1</sup> or <span class="mod">Vector</span> with a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor`,
we'll need to understand the definition first.

</div>

**Defining the joint**

Let us first start by generalizing the notion of a distribution of a single random variable $p_X: \N \to \reals$ which corresponds to a *flat* <span class="mod">List</span> of real-valued numbers satisfying non-negativity and normalization.
We will generalize the flat list to a multidimensional one, which we now know is simply a <span class="mod">Tensor</span><sup>t</sup> from the data-oriented perspective, or a function with type $p_{X^{(1)}, \dots, X^{(t)}}: \reals \times \cdots \times \reals \to [0,1]$ from the function-oriented perspective. Either way, this object is the one dimensional distribution generalized into a high dimensional distribution, known as a **joint distribution**<span class="defnote" data-refine="distribution">**joint distribution**</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS109 Probability for Computer Scientists | Joint Distributions | Lecture 11](https://www.youtube.com/watch?v=8Il2M7kbQSc&list=PLoROMvodv4rOpr_A7B9SriE_iZmkanvUg&index=12)*</span>. Evaluating

$$p_{X^{(1)}, \dots, X^{(t)}}(x^{(1)}\underbrace{,}_{\text{and}} \dots, x^{(t)})$$

produces a *single* probability for random variable $X_1$ taking on the outcome $x_1$ *and* $X_2$ taking on the outcome $x_2$ and so on, up until the random variable $X_t$ taking on the outcome $x_t$.
Because the joint can be a distribution of an arbitrary t number of random variables, it's often vectorized as $p_{\mathbf{X}}(\mathbf{x})$. The joint distribution of $t$ random variables is more general than a distribution of one, because we can now model phenomena with *several* random variables at once.

In the case of language modeling, the primary joint distribution of interest is the probability of a *fixed* t lengthed sentence occuring, which is $p_{X^{(1)}, \dots, X^{(t)}}(x^{(1)}, \dots, x^{(t)})$ or $p(\mathbf{x})$  with $x \in \reals^{t}$, where the $X_i$'th random variable models the $i$'th word in the $t$-lengthed sentence. For instance, the probability of the complete sentence `"Hello nice to meet you"` ocurring within the Internet is evaluated by (notice how this probability distribution is reporting a probability for an entire *sentence*, rather than simply the next *word*):

$$p(x^{(1)}=\text{Hello}, x^{(2)}=\text{nice}, x^{(3)}=\text{to}, x^{(4)}=\text{meet}, x^{(5)}=\text{you})$$

<div class="summary-points">
<img class="die" src="./assets/die.webp" alt="">
<div>

Note that random variables are like Python keyworded arguments (kwargs) in that $p(\cin{x_1}, \cout{x_2}) = p(\cout{x_2},\cin{x_1})$ for $t=2$, but also any arbitrary amount of $t$ random variables. That is, $p(\cin{x_1}=\text{Hello},\cout{x_2}=\text{world})=p(\cout{x_2}=\text{world}, \cin{x_1}=\text{Hello})$.

</div>
</div>

So a joint distribution is a multidimensional array — a <span class="mod">Tensor</span><sup>t</sup>,
which means we can represent joint distributions with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) with `.shape` `(V,...,V)` where `.shape` is a `t`-lengthed tuple and thus `.ndim` is `t`.
For a joint distribution of two random variables $p_{X,Y}$, whose 2 dimensional surface can be plotted. This distribution has type $p_{X,Y}: \N \times \N \to \reals$, which corresponds to a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) with a `.shape` of `(d1,d2)` — a <span class="mod">Tensor</span><sup>2</sup> or <span class="mod">Matrix</span> **matrix**<span class="defnote" data-refine="matrix">**matrix**</span> supported in $\reals^{d_1 \times d_2}$, or in other words, a $d_1$ by $d_2$ *rectangular* array that maps indices in $\{0,1,\dots,d_1\} \times \{0,1,\dots, d_2\}$ to their values in $\reals$.

Because the array for a matrix can be visualized as a rectangle when taking the data-oriented perspective  (see Figure 1.1.4)
, the first dimension $d_1$ is usually referred to as the number of **rows**<span class="defnote">**row**</span>
and the second dimension $d_2$ is referred to the number of **columns**<span class="defnote">**column**</span> — this naming of course breaks down for tensors with a higher number of dimensions than 2.
The code example initializes a matrix with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.zeros((n,m))`](), and plots the surface with `ax.plot_surface()`.

```python
import borscht
x = borscht.zeros((d1,d2))
print(x)
```

<img class="tensors" src="./assets/tensors.webp" alt="" style="display: block; margin: 0 auto;">

Figure 1.1.4

The joint of three random variables $p_{X,Y,Z}: \N \times \N \times \N \to \reals$ is plotted as what is known as a voxel plot (it's difficult to see 4 dimensions alltogether), which corresponds to a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) with a `.shape` of `(d1,d2,d3)` — a **tensor**<span class="defnote">**tensor**</span> supported in $\reals^{d_1 \times d_2}$, a *cubic* array that maps indices in $\{0,1,\dots,d_1\} \times \{0,1,\dots, d_2\} \times \{0,1,\dots, d_3\}$ to their values in $\reals$. (todo, remark on naming with tensor.)
Similarly, the tensor is initialized with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.zeros((n,m,p))`](), is filled with values, and is plotted with `ax.voxels(x)`.

```python
import borscht
x = borscht.zeros((d1,d2,d3))
print(x)
```


> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Probability with many random variables can be viewed as multidimensional array programming!** <br style="clear: both;">

(todo, warning on dimension vs rank)

<!-- 
> <iclass="owl" src="./assets/owl.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> A 10-dimensional vector is some $\mathbf{x}^{(1)} \in \reals^{10}$. A 100-dimensional vector is some $\mathbf{x}^{(2)} \in \reals^{100}$. Both vectors $\mathbf{x}^{(1)}$, and $\mathbf{x}^{(2)}$, have a rank of 1, hence why they are both considered vectors. Unfortunately with numpy a rank is stored under the <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.ndim`]() attribute. <br><br>So, a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor` whose <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.ndim`]() evaluates to 2 is not some vector $\mathbf{x}^{(3)}\in \reals^2$ but rather, an array that is some matrix $\mathbf{x}^{(4)} \in \reals^{n\times m}$, where $n$ and $m$ are unknown since <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.shape`]() was not supplied. Conversely, a multidimensional array is not simply a flat array with arbitrary length $n$ to corresponding to any vector in $\reals^n$, but rather an array with arbitrary rank $n$ corresponding to any tensor $\mathbf{x}^{(4)}\in\reals^{d_1 \times d_2 \times \cdots \times d_n}$. **That is, multidimensional arrays are more accurately described as multirank arrays!** <br style="clear: both;"> -->
<br><br>

**Using the joint**

With the notion of a [*joint distribution*](#joint-distribution) now defined, the actual joint of interest to [language modeling](#language-models) is the probability of a sentence taking on specific words $p(W_1=v_i, W_2=v_i, \dots, W_t=v_i)$ where $v_i \in V$, let $t:=2$ so that we can consider the joint of two random variables $p(\cin{W_1=v_i}, \cout{W_2=v_j})$,
which corresponds to a matrix represented by a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor` with `.shape` of `(V,V)`, in this case `(5,5)`.
In Figure 1.1.2.3, the surface on the left and the matrix on the right represent the same distribution $p_{\cin{W_1}, \cout{W_2}}(\cin{v_i},\cout{v_j})$. These values are one *possible* assignment to the function body $p_{\cin{W_1} \times \cout{W_2}}: \N \times \N \to \reals$, or equally, one *possible* assignment to the <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor`. For instance, we see that $p_{\cin{W_1}, \cout{W_2}}(\cin{\text{to}}, \cout{\text{meet}})=0.16$. (todo, it's really $p(W_1=3, W_2=4)$. (todo, table is technically infinite. t is not fixed.). Note that the corresponding $v_i \in V$ is provided, even though the distribution is defined on $\N$.

<div class="full-bleed">
<div class="dual">
  <img class="jointbars" src="./assets/jointbars.webp" alt="" style="display: block; margin: 0 auto;">
  <img class="jointmatrix" src="./assets/jointmatrix.webp" alt="" style="display: block; margin: 0 auto;">
</div>
</div>

<small>Figure I.2.3</small>

> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> In SITP, we will incrementally increase the expressivity of our next-token predictors or classifiers in order to model language more accurately. Throughout the book, we will maintain a visual language of color in addition to an algebraic one to indicate a consistent purpose or role regardless of what space an object is represented with. For instance, input sentences will be coded with <span class="okabe-blue">blue</span> whether they are strings <span class="okabe-blue">$x \in V$</span> indices <span class="okabe-blue">$i \in \N$</span> one hot vectors <span class="okabe-blue">$\mathbf{x} \in \R^{|V|}$</span>, or soon to be embeddings <span class="okabe-blue">$\mathbf{x} \in \R^{|E|}$</span>. Without loss of generality, the same holds for output tokens except coded with <span class="okabe-orange">orange</span>. More colors will also be introduced later on. This can be toggled at anytime by clicking the <span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 384 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free (Icons: CC BY 4.0) --><path d="M192 496c97.2 0 176-78.8 176-176c0-74.1-102.3-230.6-150.9-300.7c-12.3-17.7-37.8-17.7-50.1 0C118.3 89.4 16 245.9 16 320c0 97.2 78.8 176 176 176zM112 320c0 44.2 35.8 80 80 80c8.8 0 16 7.2 16 16s-7.2 16-16 16c-61.9 0-112-50.1-112-112c0-8.8 7.2-16 16-16s16 7.2 16 16z"/></svg></span> located in the top left corner next to the theme picker.
<br style="clear: both;">

- modify left figure to highlight the 0.15 and 0.16s
- why is the marginal a uniform (0.2)?

For a single random variable $W_i$, we can see that the truth of it's state is indeed distributed across the vocabulary $V$. For instance, scanning the <span class="okabe-blue">blue arrow from top to bottom</span>, we see that state of random variable $\cin{W_1}$ is distributed across five words. In particular, for one of those values $i=3$ which corresponds to $\text{to}$, it's state in of itself is distributed across $\cout{W_2}$ with the <span class="okabe-orange">orange arrow from left to right</span>. For instance, the chance of `"to meet"`should be more likely than `"to to"`.
The code for this joint is the transliteration of the matrix from Figure I.2.3 into <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) with `.shape`of `(5,5)`:

{{#nb 1.2_bigram_borscht.ipynb:8}}

<img class="borscht" src="./assets/borscht.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> Let us digress on two technical aspects of <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`: shape suffixes and indexing. <br style="clear: both;">

**Shape Suffixes and Multidimensional Indexing**

The first place to draw our attention to is in the particular choice of naming the joint distribution as `p_VV`.
The `_VV` suffix is documentation-based coding brought back from the dead<span class="sidenote-number"></span><span class="sidenote">*See Hungarian notation [https://en.wikipedia.org/wiki/Hungarian_notation](https://en.wikipedia.org/wiki/Hungarian_notation). Also see [Google's C++ Style Guide](https://google.github.io/styleguide/cppguide.html#Windows_Code) — a somewhat representative and perhaps canonical standard of most source conventions — frown on Hungarian notation. Finally see [Tensor Considered Harmful (Rush 2019)](https://nlp.seas.harvard.edu/NamedTensor) and [Named Tensor Notation (Chiang et al. 2021)](https://namedtensor.github.io/).*</span>
as a reading aid to humans and fellow LLMs to denote that the <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) has a `.shape` of `(V, V)`, where in this case `V` evaluates to 5. We even assert such fact with `assert p_VV.shape == (V, V)`.
Such judgement can actually be enforced by typechecking dynamically at runtime with the [`jaxtyping`](https://docs.kidger.site/jaxtyping/) Python package, particularly `Float[np.ndarray, "V V"]` (expand on jaxtyping and python typechecking):

{{#nb 1.2_bigram_borscht.ipynb:9 hl=4-5,20-21,30-32}}

The function `printp_VV` takes a parameter `p_VV` with type `Float[np.ndarray, "V V"]`,
so the first invocation with the argument `p_VV` itself passes.
Mutating `p_VV` to alias a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor` with `.shape` `(3,)`
and applying the function a second time results in a type error.

Second, notice how the value of $p_{\cin{W_1}, \cout{W_2}}(\cin{\text{to}}, \cout{\text{meet}})$
is retrieved with `p_VV[toi, meeti]`. (todo, curry by indexing into first or second):

{{#nb 1.2_bigram_borscht.ipynb:10}}

<img class="borscht" src="./assets/borscht.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> Digression over! <br style="clear: both;">

Now, with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` technicalities of shape suffixes and indexing aside, let us move onto the next probabilistic concept of the marginal.
From this joint distribution of two random variables $p_{\cin{W_1}, \cout{W_2}}$, we can *recover* both distributions of single random variables $p_{\cin{W_1}}$ and $p_{\cout{W_2}}$.

<img class="jointmatrixmarginal" src="./assets/jointmatrixmarginal.webp" alt="" style="display: block; margin: 0 auto;">

Consider again that second "level" of distribution. That is, the specific state of $\cin{W_1=\text{to}}$ being distributed in of itself across the first row of the matrix according to $\cout{W_2}$. We can "take out" the randomness of $\cout{W_2}$ by *summing* all the entries in the first row, and no longer have this second level or axis of state being distributed, and are simply left with $p_{\cin{W_1}}(\text{to})=0.2$. In general, for any $v_i$, we have that $p_{\cin{W_1}}({\cin{v_i}})=\sum\limits_{v_j \in V}p_{\cin{W_1}, \cout{W_2}}(\cin{v_i},\cout{v_j})$. Note that $\cin{v_i}$ is fixed! In the context of recovering a distribution of a single random variable *from* a joint distribution, such single random variable distribution is referred to as the **marginal distribution**<span class="defnote">**marginal distribution**</span>.
Transliterating this to <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`, we use <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor.sum()`<span class="defnote"><img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">**`borscht.Tensor.sum`**</span> **reduce operation**<span class="defnote">reduction</span> (expand):

<div class="dual">

<img class="jointmatrixmarginal" src="./assets/jointmatrixmarginal.webp" alt="" style="display: block; margin: 0 auto;">

{{#nb 1.2_bigram_borscht.ipynb:11}}

</div>

(todo: generalize for $t$ randvars) [`torch.sum`](https://docs.pytorch.org/docs/2.13/generated/torch.sum.html#torch.sum)
<br><br>

#### 1.1.4 The Inference of Conditional with Chain Rule and Independance

<small class="secnav">[$\leftarrow$ §1.1.3](#113-the-joint-and-marginal-with-tensor-broadcasting) [$\uparrow$ Table of Contents](#11-from-deterministic-to-stochastic-logic) [§1.1.5 $\rightarrow$](#115-summary)</small>

After generalizing the notion of a distribution into a joint distribution, and recovering marginals from said joint, we are now finally ready to backtrack to refining the notion of the conditional.
$p_{\cin{W_1}, \cout{W_2}}(\cin{\text{to}}, \cout{\text{meet}})=\frac{0.16}{0.2}=0.8$.

**conditional distribution**<span class="defnote" data-refine="conditional-distribution">**conditional distribution**</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS109 | Conditional Probability and Bayes | Lecture 4](http://youtube.com/watch?v=NHRoXvPaZqY&list=PLoROMvodv4rOpr_A7B9SriE_iZmkanvUg&index=4)*</span>

$$
\underbrace{p_{\cout{Y}|\cin{X}}(\cout{y}|\cin{x})}_{\text{conditional}}\stackrel{\triangle}{=} \frac{\overbrace{p_{\cout{Y},\cin{X}}(\cout{y},\cin{x})}^{\text{joint}}} {\underbrace{p_{\cin{X}}(\cin{x})}_{\text{marginal}}}
$$

so, the conditional is defined as the joint over the marginal distribution that is being conditioned on. **chain rule**<span class="defnote">**chain rule**</span> **product rule**<span class="defnote">**product rule**</span> (decomposing a joint of sentences with a chain of conditionals over words requires proof (ntermezzo).)
with an inference loop,
namely predicting a distribution over the next token, sampling and appending a token to the history and repeating.
**independance (todo)**<span class="defnote">**independance**</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS109 Probability for Computer Scientists | Independance | Lecture 5](https://www.youtube.com/watch?v=zTJDZ2wmaRU&list=PLoROMvodv4rOpr_A7B9SriE_iZmkanvUg&index=5)*</span>, **chance**, **likelihood**, or **belief**

We can further clarify our notion of **language models**<span class="defnote" data-refine="language-models">**language models**</span>
to [*next-token predictors*](#language-models) performing [classification](#language-models-refine-2)
which then *auto-regressively* feeding such classifying prediction into the next evaluation via chain or product rule.



More generally,
**broadcasting**<span class="defnote">**broadcasting**</span>
*broadcast divide*

> There is a rule you should learn at long last,<br>
> combination of tensors the task.<br>
> Dims right-aligned,<br>
> extra left 1s assigned,<br>
> match paired dimensions: Broadcast!
>
> <div class="verse-aside-figure">
> <img class="hand-flame" src="./assets/hand-flame.webp" alt="">
> <div class="verse-aside-shapes">
> <span>9 x 1 x 3</span>
> <span><span class="verse-aside-supplied">1 x</span> 8 x 1</span>
> <span class="verse-aside-sum">9 x 8 x 3</span>
> </div>
> </div>

[Tensor Puzzles (Sasha Rush, Marcos Treviso)](https://github.com/srush/Tensor-Puzzles)

{{#nb 1.2_bigram_borscht.ipynb:12}}

#### 1.1.5 Summary

<small class="secnav">[$\leftarrow$ §1.1.4](#114-the-inference-of-conditional-with-chain-rule-and-independance) [$\uparrow$ Table of Contents](#11-from-deterministic-to-stochastic-logic) [§1.2 $\rightarrow$](#12-next-token-prediction-is-classification-and-compression)</small>

In summary,

<div class="summary-points">
<img class="die" src="./assets/die.webp" alt="">
<div>

- **A distribution is a <span class="mod">List</span> of numbers between zero and one *and* sum to one!**
- **Conditional probability is a distribution of the output random variable given the input random variable!**
- **Random variables are *not* explicitly coded! Random variables being conditioned *on* are *no* longer random! Random variables generalize deterministic variables!**
- **Tensors are multi~~dimensional~~nested arrays!**
- **Probability can be viewed as array programming!**
- **Probability with many random variables can be viewed as multidimensional array programming!**

</div>
</div>

For further reading on the shift from deterministic to **stochastic** modeling and core probabilistic rules such as **product/chain rule** and **sum rule**, see [Probability Theory — The Logic of Science (Jaynes 2003)]() Chapter 1. Plausible Reasoning. and Chapter 2. The Quantitative Rules respectively.
For a more formalized and conceptual presentation of probability, we can jump to [Intermezzo I.4 Probability Spaces and their Distributions]().
We are now ready to transition from *evaluating* distributions with probability to *estimating* them with statistics.

<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

### 1.2 Next Token Prediction is Classification and Compression
<small class="secnav">[$\leftarrow$ §1.1](#11-from-deterministic-to-stochastic-logic) [$\uparrow$ Table of Contents](#table-of-contents) [§1.3 $\rightarrow$](#13-from-discrete-to-dimensional-data)</small>

> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;">  In which we shift our perspective from coding deterministic variables with software 1.0 to recovering, inferring, or estimating random variables (and thus their distributions) with software 2.0; settle for good rather than perfect by implementing our first language model by counting [Ngram](https://en.wikipedia.org/wiki/Word_n-gram_language_model) conditionals with Markovian bias following Markov in 1913 and Shannon in 1948; evaluate such language model based on it's ability to compress;
understand how intelligence is both prediction and compression using two sides of the same coin — probability theory and information theory; which all prepares us for [§1.3 From Discrete to Dimensional Data](#13-from-discrete-to-dimensional-data) where we modify both the method and architecture from counting ngrams to estimating the parameters of a perceptron, following McCullough and Pitts in 1943, and Rosenblatt in 1958. <br style="clear: both;">

<!-- > [!NOTE]
> <img class="owl" src="./assets/owl.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> This is an important chapter for the method of maximum likelihood estimation, as well as the evaluation of bias variance tradeoff and the curse of dimensionality will be applied to linear models in the following sections. Moreover, in [Chapter 3. Self-Supervised Sequence Modeling with Deep Networks](#3-self-supervised-sequence-modeling-with-deep-networks), we will explore how deep nets solve the bias variance tradeoff and the curse of dimensionality with double descent and decomposition respectively. Make sure to read carefully. <br style="clear: both;"> -->

<div class="toc">

- [1.2 Next Token Prediction is Classification and Compression](#12-next-token-prediction-is-classification-and-compression)
  - [1.2.1 The Estimation of Software 2.0 with Stochastic Matrices](#121-the-estimation-of-software-20-with-stochastic-matrices)
  - [1.2.2 Estimating the Counts of Markov Biased Conditionals](#122-estimating-the-counts-of-markov-biased-conditionals)
  - [1.2.3 The Scoring of Software 2.0 with Entropy](#123-the-scoring-of-software-20-with-entropy)
  - [1.2.4 Summary](#124-summary)

</div>

#### 1.2.1 The Estimation of Software 2.0 with Stochastic Matrices
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#12-next-token-prediction-is-classification-and-compression) [§1.2.2 $\rightarrow$](#122-estimating-the-counts-of-markov-biased-conditionals)</small>

<div class="dropcap">

Estimating, inferring, recovering conditional distributions $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$ lies at the heart of programming software 2.0,
standing in stark contrast to programming software 1.0 line by line.
Rather than explicitly program the white box internals of a language model with explicit rules and representations like the systems of
<span class="smallcaps">ELIZA</span>, <span class="smallcaps">LUNAR</span>, and <span class="smallcaps">CYC</span>,
perhaps we can implicitly program it as a black box with some sort of external pressure from statistical methods like the <span class="smallcaps">GPT-2</span> system.

</div>

Large language models are trained using methods from the discipline of **deep learning**<span class="defnote" data-refine="deep-learning">**deep learning**</span>,
which in turn are based in **machine learning**<span class="defnote" data-refine="machine-learning">**machine learning**</span>,
which in turn are based in **statistical learning**<span class="defnote">**statistical learning**</span><span class="sidenote-number"></span><span class="sidenote">*Actually, the implementation of learning is not just limited to the stochastic and infinitely continuous methods of software 2.0, more classically known as connectionism. It's also possible to implement with logical and finitely discrete methods of software 1.0 (symbolism), albeit with much less success. See inductive logic programming also known as reverse deduction [https://en.wikipedia.org/wiki/Inductive_logic_programming](https://en.wikipedia.org/wiki/Inductive_logic_programming).*</span>,
which in turn are based in **statistical inference**<span class="defnote">**statistical inference**</span>,
which in turn employs the use of **statistical estimation**<span class="defnote">**statistical estimation**</span>.
So before we can amplify human's with super intelligence,
we'll need to understand one of the core foundational pillars of the discipline, which lies in statistical estimation.

Describing statistical machine learning at the 10,000 foot view,
people in the business of estimation such as frontier AI labs
are given data (in statistical jargon, observe samples) like the internet and would like to *estimate* distributions (of the population) from said data,
namely a $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$ like <span class="smallcaps">GPT-2</span>.
Because distributions are functions, statistical estimation is also known as **function approximation**<span class="defnote">**function approximation**</span>.
For large language models like <span class="smallcaps">GPT-2</span>, such a conditional is the probability of the next word given those that have already occured, provided by the user's prompt.
In [§1.1 From Deterministic to Stochastic Logic](#11-from-deterministic-to-stochastic-logic),
we saw that with the input text `"Hello world, nice to meet"` as the history $\mathbf{x}$,
<span class="smallcaps">GPT-2</span> produces a conditional distribution with a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor` of `.shape` `(V,)` which corresponds to a vector with support in $\reals^{|V|}$
— since we are only taking the top 10 most likely words though, `.shape` is `(10,)` with support in $\reals^{10}$.
The whole name of the language modeling game is $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$.

Estimation of distributions is one possible activity of making *inferences* from data.
In contrast to simply *describing* data<span class="sidenote-number"></span>
<span class="sidenote">*See [https://en.wikipedia.org/wiki/Descriptive_statistics](https://en.wikipedia.org/wiki/Descriptive_statistics).*</span>,
making *inferences* from data is to carry out some final conclusion from a starting set of premises.
The word infer comes from it's root word *inferre* which in Latin means "to bring into" or "carry in".
Rather than make conclusions such as programs of proof<span class="sidenote-number"></span>
<span class="sidenote">*There is a formal correspondance between the two described the Curry-Howard-Lambek correspondance, not just a vague resemblance — types are propositions, and programs are proof. Go take a course in functional programming! See Philip Wadler's talk on [Propositions as Types](https://www.youtube.com/watch?v=IOiZatlZtGU), or the [bonus chapter](https://cs3110.github.io/textbook/chapters/adv/curry-howard.html) in Cornell's CS 3110 textbook, a phylogenetic cousin of <span class="smallcaps">SICP</span>.*</span> with the **deductive**<span class="defnote">**deductive**</span> inference of classical Aristotelian logic however,
deep learning is after distributions with the **inductive**<span class="defnote">**inductive**</span><span class="sidenote-number"></span><span class="sidenote">*See [https://plato.stanford.edu/entries/induction-problem/](https://plato.stanford.edu/entries/induction-problem/)*</span> inference of probabilistic logic.
Deductive inference brings forth deterministic conclusions from premises that are known to be true,
whereas inductive inference brings forth probabilistic conclusions from observations that are observed.
Another useful method of statistical inference is *hypothesis testing*<span class="sidenote-number"></span><span class="sidenote">*See [https://en.wikipedia.org/wiki/Statistical_hypothesis_test](https://en.wikipedia.org/wiki/Statistical_hypothesis_test).*</span>, the process of
deciding whether observed data provide sufficient evidence to reject a null hypothesis.


> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Software 1.0 makes *deductive* inferences,<br>software 2.0 makes *inductive* inferences!** <br style="clear: both;">

Estimation however is *the* primary statistical method of inference used in machine learning
because we'd like to model complex phenomena that is intractable for software 1.0
— such as vision, language, and speech — becuase there are too many parts to count!
For language modeliing in particular, once a conditional distribution like $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$ is estimated from internet data by research labs, users can *use* such a distribution in order to *generate* sentences with an inference loop.
That is evaluating the distribution over the next token, sampling a token, appending it to the input, and repeating.
Such generation is why the most recent wave of statistical methods from software 2.0 are coloquially known as **genai**<span class="defnote">**genai**</span>, with other previous monikers being **big data**<span class="defnote">**big data**</span>, **data mining**<span class="defnote">**data mining**</span>, **data science**<span class="defnote">**data science**</span>, and **pattern recognition**<span class="defnote">**pattern recognition**</span>.

<img src="./assets/probstat.webp" />

<div class="gpt2-widget" style="
  font-family: var(--mono-font, 'Source Code Pro', monospace);
  font-size: 0.85em;
  background: var(--quote-bg);
  border-radius: 6px;
  padding: 1rem;
  margin: 1.5rem 0;
">
  <div style="opacity:0.5;font-size:0.8em;margin-bottom:0.5rem;user-select:none;">GPT-2 2019 · next-token probabilities · runs in your browser</div>
  <form class="gpt2-form" style="display: flex; gap: 0.5rem;">
    <input class="gpt2-input" type="text" autocomplete="off" value="Hello world, nice to" placeholder="type a prefix…" style="
      flex: 1;
      min-width: 0;
      background: var(--bg);
      color: var(--fg);
      border: 1px solid var(--quote-border, #444);
      border-radius: 4px;
      padding: 0.4rem 0.6rem;
      font: inherit;
      outline: none;
    ">
    <button type="submit" style="
      background: var(--quote-bg);
      color: var(--fg);
      border: 1px solid var(--quote-border, #444);
      border-radius: 4px;
      padding: 0.4rem 0.8rem;
      font: inherit;
      cursor: pointer;
    ">predict</button>
  </form>
  <div class="gpt2-status" style="opacity:0.5;font-size:0.8em;margin:0.6rem 0;">press predict — GPT-2 (~250 MB) downloads on first use, then runs locally</div>
  <div class="gpt2-out"></div>
</div>
<script type="module" src="assets/gpt2/gpt2-widget.js"></script>
<small>Interactive Figure 1.2.1</small>

This difference in the relationship of a large language models' producers and users
is the primary distinction between between **probability**<span class="defnote">**probability**</span> and **statistics**<span class="defnote">**statistics**</span>.
Namely, producers of a large language model have the goal of *estimating*, *inferring* or *recovering*
the conditional distribution $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$ from data,
whereas users of a large language model take the recovered distribution and evaluate it within an inference loop to *generate* data.

This distinction between the two is more broadly known as the difference between **analysis**<span class="defnote">**analysis**</span> and **synthesis**<span class="defnote">**synthesis**</span><span class="sidenote-number"></span><span class="sidenote">*See [https://plato.stanford.edu/entries/analytic-synthetic/](https://plato.stanford.edu/entries/analytic-synthetic/)*</span>,
meaning, researchers analyze the observed data of the internet and recover an estimated distribution
whereas users synthesize data and generate sentences.
Sometimes the two terms are referred to with direction in time: analysis is the **backward**<span class="defnote">**backward**</span> direction synthesis is the **forward**<span class="defnote">**forward**</span> direction.
Throughout the book, we will incrementally explore increasingly expressive languge models
that can do a better job at inferring $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$ from data.


> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Statistics *estimates* distributions,<br>probability *evaluates* them!** <br style="clear: both;">

Lastly, the availibility of said data determines the regime of statistical learning.
That is, if sample data is available in the form of input-output pairs
$d:=\{(\mathbf{x}^{(i)}, \mathbf{y}^{(i)})\}_{i=1}^{n}$, then the regime is known to be **supervised learning**<span class="defnote">**supervised learning**</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS229 Machine Learning Lecture 2: Supervised Learning Setup](https://www.youtube.com/watch?v=cmNIMjPYdgM&list=PLaqpC4kq8Gpw&index=2)*</span> or **self-supervised learning**<span class="defnote">**self-supervised learning**</span>, for the machine that is attempting to learn a distribution via induction is being *supervised* with the expected outputs.
In contrast, the regime where such data is unavailable is known as **unsupervised learning**<span class="defnote">**unsupervised learning**</span>, wherre the goal of inference moreso *understanding* the data as clustering it into semantically meaningful groups or dimensionality reduction.

in the regime of supervised learning the goal is the aforementioned statistical estimation of a function
that predicts the expected output given the input. For instance, with the following self-supervised dataset

<div class="full-bleed">
<div class="dsx"><noscript>This figure fetches real training documents from The Pile, FineWeb and Nemotron on Hugging Face, and needs JavaScript.</noscript></div>
</div>
<script type="module" src="assets/datasets/datasets-widget.js"></script>
<small>Interactive Figure 1.2.2</small>

<div class="dual">

$$
\begin{aligned}
d:= &\{ \\
    &( \underbrace{\text{"Hello world, nice to"}}_{\mathbf{x}^{(1)}}, \underbrace{\text{"meet"}}_{\mathbf{y}^{(1)}} ) \\
    &(\text{"Hello world, nice to"}, \text{"see"}) \\
    &(\text{"Hello world, nice to"}, \text{"finally"}) \\
    &(\text{"Hello world, nice to"}, \text{have"}) \\
  \}
\end{aligned}
$$

{{#nb 1.2_bigram_borscht.ipynb:4}}

</div>

Moreover, the regime of supervised learning is further refined depending on the kind of output the estimated function $f: \mathscr{X} \to \mathscr{Y} $is predicting.
In the case of a *categorical* output, the supervised learning is known as **classification**<span class="defnote" data-refine="classification">**classification**</span> for the machine's goal (the estimated function's output) is trying to classify the input's category.
**Modeling language**<span class="defnote" data-refine="language-models">**language models**</span> as next-token prediction is in fact an instance of classification
since it is classifying the next most likely token $y \in \mathscr{Y}=V$ given an input sentence $(x^{(1)},\dots,x^{(t)}) \in \mathscr{X}=V^{*}$
This stands in contrast to the case when the output that the estimated function is predicting is *quantitative*, which is known as **regression**<span class="defnote" data-refine="regression">**regression**</span>.


> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Language modeling is self-supervised classification!** <br style="clear: both;">

Somewhat more confusingly, depending on the domain or context of statistical modeling,
the terminology for inputs $x$ and outputs $y$ might be further refined.
That is, inputs and outputs are also referred to as **independent variable**<span class="defnote">**independent variable**</span>
and **dependent variables**<span class="defnote">**dependent variable**</span> respectively,
as well as
**predictors**<span class="defnote">**predictors**</span>
and **responses**<span class="defnote">**responses**</span> in the context of experimental design.
They can also be referred to as
**features**<span class="defnote">**features**</span>
and **targets**<span class="defnote">**targets**</span>
— the difficulty of naming is not limited to the discipline of
programming!<span class="sidenote">*See [https://martinfowler.com/bliki/TwoHardThings.html](https://martinfowler.com/bliki/TwoHardThings.html)*</span>.
Whatever we want to call them, at the heart of statistical learning, machine learning and deep learning is the activity of estimation, or the approximation of functions with inputs and outputs $f: \mathscr{X} \to \mathscr{Y}$.
**two cultures of statistics**<span class="defnote">**two cultures of statistics**</span>

<div class="summary-points">
<img class="die" src="./assets/die.webp" alt="">
<div>

Inference is an overloaded term, and hence ambiguous without context! In generative AI the term inference refers to the forward process of evaluating a population's distribution $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$ in order to generate samples via prediction. In classical statistics the term inference refers to the backward process of inferring a population's distribution from observed samples

</div>
</div>

(2026. dec 7 monday todo: reconcile discriminant and probobabilistic discriminant)
(todo, also mention how function approximation is not only using a function but also modeling a function)But for the classification of language modeling, how do we reconcile the goal of estimating some function $f: V^{*} \to V$, when <span class="smallcaps">GPT-2</span> is the probability distribution $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$
  of type $p_X: \N \to [0,1]$? The way we reconcile such a type mismatch is to map over words from their string representations in $V$ to their index representations in $\N$ with a [`dict[str, int]`](https://docs.python.org/3/tutorial/datastructures.html#dictionaries) instantiated by `{c:i for i,c in enumerate(v)}`

<div class="dual">

<img class="vocabindexmap" src="./assets/vocabindexmap.webp" alt="" style="display: block; margin: 0 auto; height: 200px;">

{{#nb 1.2_bigram_borscht.ipynb:2}}

</div>

However, note that the input type of a next-token classifier are sentences $(x^{(1)}, x^{(2)}, x^{(t)}) \in V^{*}$.
(todo: BTD)

$$
V \xrightarrow{I} \mathbb{N} \xrightarrow{p} \Delta^{|V|} \xrightarrow{Q} \mathbb{N} \xrightarrow{I^{-1}} V
$$

Stated once more, the trillion dollar question is the following:<br>
**how do we go about estimating the conditional distribution $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$?**.

#### 1.2.2 Estimating the Counts of Markov Biased Conditionals
<small class="secnav">[$\leftarrow$ §1.2.1](#121-the-estimation-of-software-20-with-stochastic-matrices) [$\uparrow$ Table of Contents](#12-next-token-prediction-is-classification-and-compression) [§1.2.3 $\rightarrow$](#123-the-scoring-of-software-20-with-entropy)</small>

<div class="dropcap">


Estimating, inferring, recovering conditional distributions $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$ using inductive inference lies at the heart of programming software 2.0 with statistical machine learning. For large language models in particular, we are in the regime of self-supervised classification, where the classifier assigns a categorical output from the vocabulary given a sequence of inputs from the same vocabulary. Let us now implement our first language model known as the Ngram model following Andrej Markov in 1913 and Claude Shannon in 1948.

</div>

Now that we understand the process of [*modeling language*](#language-models) as a [*next-token predictor*](#next-token-prediction-2) is to estimate a [*classifier*](#classification) $p(y|x^{(1)},\dots,x^{(t)}$) which assigns a next word $y \in V$ given a sentence $(x^{(1)}, \dots, x^{(t)})$ where $x^{(i)} \in V^{*}$ all under a [*self-supervised*](#self-supervised-learning) setting with access to input-output paired data $d := \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{n}$,
and moreover, that the [*conditional*](#refine-conditional-distribution-2) is precisely defined as the [*joint*](#refine-distribution-2) over the [*marginal*](#marginal-distribution), **can we simply evaluate the [*broadcasted*]() divide of the joint over the marginal?**

Historically speaking, probability originated in techniques of advanced counting known as **combinatorics**<span class="defnote">**combinatorics**</span> within the context of gambling, where distributions of probabilities could be calculated *a priori* or *ex-ante*  (meaning, before and without having seen any data) with no backward direction.
For instance, the probability of flipping heads, rolling a six, or drawing the ace of hearts
is $\frac{1}{2}$, $\frac{1}{6}$, $\frac{1}{52}$ respectively,
(and thus the distribution of outcomes of their single random variables $p_X(x)$ is simply a <span class="mod">Tensor</span><sup>1</sup> or <span class="mod">Vector</span> where all numbers are those same values).
While tractable in scenarios where the assumptions of the model held up (namely, assuming all outcomes are equally likely),
it soon becomes intractable once such assumptions no longer hold. The clearest example is the unfair coin, die, or card, while the more practical extension of the theory outside of gambling is that of finding probabilities from populations of interest. i.e the probability of a certain cancer, salary, etc. The distribution of the English language's next word is absolutely not one with equally likely outcomes.<br><br>
**So intuitively speaking, how would we go about finding<br>the distribution for any gambling device that was rigged?**

> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Pause and think!** <br style="clear: both;">

The simple idea known as the **frequentist**<span class="defnote">**frequentist**</span> interpretation is to carry out the **experiment**<span class="defnote">**experiment**</span> a large number of times $n$,
*counting* the number of **trials**<span class="defnote">**trials**</span> each outcome $x$ occurs.
In the limit — as the the number of trials approaches infinity — we expect the ratio of trials resulting in the outcome *to* the total number of trials carried out which is known as the **relative frequency**<span class="defnote">**relative frequency**</span> converges to the true **probability**<span class="defnote" data-refine="probability">**probability**</span>.
That is,

$$
p_x \stackrel{\triangle}{=} \lim_{n \to \infty} \frac{count(x)}{n} \tag{1.2.1.1}
$$

where $p_x$ is the probability of the random variable $X$ taking on the outcome $x$,
and thus the distribution $p_X(x)$ is the <span class="mod">Tensor</span><sup>1</sup> or <span class="mod">Vector</span>
of $p_x$'s.

The reason why it's called the frequentist's interpretation of probability is self-evident — the probabilities can be **objectively**<span class="defnote">**objective**</span><span class="sidenote-number"></span><span class="sidenote">*Sorry E.T. Jaynes.*</span> verified by experiment. For instance, see Interactive Figure 1.2.3,
which stands in contrast to the **Bayesian**<span class="defnote">**Bayesian**</span> interpretation of probability which is **subjective**<span class="defnote">**subjective**</span>.
Usually the availability of data determines which perspective we hold, and the Bayesian perspective is something we'll learn more about later.
All to say that probabilities can come from various places!

<iframe loading="lazy" src="./assets/rigged_die.html" title="histogram of a rigged die converging to its distribution" frameborder="0" style="display: block; width: 100%; max-width: 560px; aspect-ratio: 600 / 410; margin: 0 auto"></iframe>

<small>Interactive Figure 1.2.3</small>


> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Probability is the ratio of trials that result in the outcome *to*<br> the number of trials carried out! (1.2.1.1)** <br style="clear: both;">

Armed with the relative frequency estimate of a single random variable's distribution $p_X(x)$,
let us now do the same for the random variable of interest to language modeling —
the conditional random variable $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$.

Rather than strive for perfection, we can achieve the good by introducing some **bias**<span class="defnote">**bias**</span>, known as the **Markov assumption**<span class="defnote">**markov assumption**</span>.

**non-parametric**<span class="defnote">**non-parametric**</span>
**curse of dimensionality**<span class="defnote">**curse of dimensionality**</span>

{{#nb 1.2_bigram_borscht.ipynb:3}}

<div class="dual">

<img class="conditional" src="./assets/conditional.webp" alt="">

{{#nb 1.2_bigram_borscht.ipynb:5}}

</div>


<div class="dual">

$$
chain rule
$$

{{#nb 1.2_bigram_borscht.ipynb:6}}

</div>

#### 1.2.3 The Scoring of Software 2.0 with Entropy
<small class="secnav">[$\leftarrow$ §1.2.2](#122-estimating-the-counts-of-markov-biased-conditionals) [$\uparrow$ Table of Contents](#12-next-token-prediction-is-classification-and-compression) [§1.2.4 $\rightarrow$](#124-summary)</small>

<div class="dropcap">

Information is inverse probability, and how *well* an estimated conditional distribution of next tokens $p_{Y|X^{(1)}, \dots, X^{(t)}}(y|x^{(1)}, \dots, x^{(t)})$ is able to <span class="defnote">**compress**</span> information determines the quality of a self-supervised language model.
This is also the primary notion that attempts to naturalize the phenomena of intelligence: **intelligence *is* prediction *is* compression**.
Up ahead, we transition our method of estimation from non-parametric counting to parametric estimation which requires some way of **scoring** and **optimizing** our various architectures with a measure.
The measure for how *well* a self-supervised language model is able to predict or classify the next token is formalized by the concept of compression from information theory building off probability, and is a metric which frontier labs have been improving over time.

Intuitively, conceptualizing **information**<span class="defnote" data-refine="information">**information**</span> as the inverse probability
means that if an outcome with a high chance of happening occurs, not much information is being shared.
For instance, people are not **surprised**<span class="defnote">**surprised**</span> when told the weather has a high chance of clouds.
However, when told that the weather has a high chance of a hurricane, people are surprised perhaps even shocked — this is because an outcome with a *traditionally* (or, **prior**<span class="defnote">**prior**</span><span class="sidenote-number"></span><span class="sidenote">*These prior probabilities come from a different place than empirical probabilities. We'll learn more about this soon.*</span>) low chance is occuring.
Lots of information is shared when surprise happens!

> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Information is inverse probability! (1.2.3.1)** <br style="clear: both;">

Applying this notion of information as surprise to the phenomena of intelligence, we are inexorably drawn to the idea of **compression**.
For example, consider reading any given textbook.
The *less* surprised we are, then the *more* we have **compressed**<span class="defnote">**compressed**</span> the substance of the book.
for the text doesn't provide much additional information that we didn't already know.
In contrast, the *more* surprised or perhaps confused upon reading a given text, the *less* we have compressed the textbook.
A good example is the difference in experience when reading a grade school algebra textbook versus a graduate-level quantum physics textbook.

</div>

<div class="full-bleed">

<div class="dual">

<img class="perp_oai" src="./assets/perp_oai.webp">

<img class="perp_ant" src="./assets/perp_ant.webp">

</div>

</div>

<small>Figure 1.2.4 Perplexities of OpenAI and Anthropic [(Pachocki 2026)](https://openai.com/index/perplexity-and-intelligence/) and [(Kaplan 2026)](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)</small>

As the frontier labs increasingly minimizing the surprise of models' (and thus maximizing their compression) when reading internal monorepo code
— note that the OpenAI and Anthropic monorepos are different and thus the raw values not comparable — capabilities have met the intelligence of high school, undergraduate, and graduate students, finally to expert-level medalists.
So what do we precisely mean when we say information is inverse probability?
Formally, **information**<span class="defnote" data-refine="information">**information**</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Introduction to Compression, Inf.Theory and Entropy Lecture 2: Entropy and Data Compression](https://youtu.be/y5VdtQSqiAI?list=PLruBu5BI5n4aFpG32iMbdWoRVAA-Vcso6&index=2&t=647)*</span> is defined as

<div class="dual dual-gutter">

$$
\begin{aligned}
h: \N &\to [0, \infty] \\
x &\mapsto -\log_2 p_X(x) \tag{1.2.3.1}
\end{aligned}
$$

{{#nb entropy.ipynb:information}}

</div>

which, while the inverse probability term is expected,
**what motivates the logarithm?** Following the intuition of information as inverse probability, can we forgo applying another function to the probability? If not, are there any other possible functions besides the logarithm?
It turns out that the logarithm is *fundamental*, and to explain *why*,
we need to zoom our perspective from encoding information with the intuitive unit of human "surprise"
to that of the 1 or 0 — the computer **bit**<span class="defnote" data-refine="bit">**bit**</span>.

As programmers we are quite familiar with encodings, the most well-known probably being **ASCII encoding**<span class="defnote">**ASCII encoding**</span>, and it's **UTF-8**<span class="defnote">**UTF-8**</span> extensions.
In ASCII, the vocabulary or alphabet are characters rather than words — there are a total of 128 of them, and they are encoded with $2^7$ bits.
However, can we do better than encoding each character with 7 bits? Can we get it down to 6 bits? 5 bits? 4 bits?
ASCII-encoding does *nothing* to take advantage of the *distribution* of characters — namely, how vowels like a e i o u appear more often than consonants.
**Huffman encoding**<span class="defnote">**Huffman encoding**</span>
**prefix code**<span class="defnote">**prefix code**</span>
Intuitively speaking, **perfect compression**<span class="defnote">**perfect compression**</span> *should* look like **random noise**<span class="defnote">**random noise**</span>!

> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Perfect compression *is* (equally likely) random noise!** <br style="clear: both;">

Then, starting with the fact the distribution assigns an equally likely probability to each outcome
in a sample space of $2^n$ possible encodings (by the step rule of counting) we can isolate and derive for the number of bits $n$:

$$
\begin{align}
p_x &= \frac{1}{2^n} \notag \\
{\log}_2(p_x) &= -n \notag \\
-{\log}_2(p_x) &= n \tag{1.2.3.2}
\end{align}
$$

Pause for a moment to really internalize such a profound and beautiful idea.
We first introduced the notion of the *bit* as the discrete 1 or 0 we as programmers are quite familiar with.
However, this derivation explains *why* the unit of information $h(x)$ is *in* **bits**<span class="defnote" data-refine="bit">**bit**</span>,
which when defined as the inverse log probability, *can* be generalized as a continuous value rather than simply being a discrete 1 or 0!

> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **The logarithm of the probability *is* the *continuous number* of bits needed to encode an outcome! (1.2.3.2)** <br style="clear: both;">

Motivating the logarithm from perfect compression is visualized excellently in Video Figure 1.2.5

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/l6DKRf-fAAM?si=4Ee7_pRjZfLteRs2"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

[Reinventing Entropy | Compression is Intelligence Part 1 (3Blue1Brown 2026)](https://youtu.be/l6DKRf-fAAM?si=e0CzpHt6EX0ZknoB)

<small>Video Figure 1.2.5</small>

Intuitively, Video Figure 1.2.5 also introduces the measure of **entropy**<span class="defnote">**entropy**</span> as
average information. and **expectation**<span class="defnote">**expectation**</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS109 Probability for Computer Scientists | Random Variables and Expectation | Lecture 6](https://www.youtube.com/watch?v=8QCg2ur-3fo&list=PLoROMvodv4rOpr_A7B9SriE_iZmkanvUg&index=6)*</span>
*area*
**limit of compression**<span class="defnote">**limit of compression**</span> lower bound
Formally, **Noiseless Coding Theorem**<span class="defnote">**Noiseless Coding Theorem**</span>

Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.

<div class="dual dual-gutter">

$$
\begin{aligned}
H: (\N \to [0,1]) &\to [0, \infty] \\
p_X &\mapsto \sum \limits_{x \in \N} p_X(x) \, h(x) \\
    &= -\sum \limits_{x \in \N} p_X(x) \log_2 p_X(x) \tag{1.2.3.3}
\end{aligned}
$$

{{#nb entropy.ipynb:entropy}}

</div>

> <img class="die" src="./assets/die.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Entropy is the limit of compression!** <br style="clear: both;">

**perplexity**<span class="defnote">**perplexity**</span>

<div class="dual dual-gutter">

$$
\begin{aligned}
PPL: (\N \to [0,1]) &\to [1, \infty] \\
p_X &\mapsto 2^{H(p_X)} \tag{1.2.3.4}
\end{aligned}
$$

{{#nb entropy.ipynb:perplexity}}

</div>

So let us evaluate the surprise of our Ngram model on the name and Shakespeare dataset.


<div class="dual">

$$
\begin{aligned}
PPL(p_X) &= 2^{H(p_X)} \\
         &= 2^{-\sum_{x \in \N} p_X(x)\log_2p_X(x)}
\end{aligned}
$$

{{#nb 1.2_bigram_borscht.ipynb:7}}

</div>

Previously we've mentioned that throughout our journey, we will incrementally explore increasingly expressive languge models that can do a better job at modeling the conditional distribution of language culminating in GPT-2’s transformer architecture.
Now we know precisely what we mean by "better" — **minimizing surprise, which is the measure of compression!**


#### 1.2.4 Summary

<small class="secnav">[$\leftarrow$ §1.2.3](#123-the-scoring-of-software-20-with-entropy) [$\uparrow$ Table of Contents](#12-next-token-prediction-is-classification-and-compression) [§1.3 $\rightarrow$](#13-from-discrete-to-dimensional-data)</small>

In summary,

<div class="summary-points">
<img class="die" src="./assets/die.webp" alt="">
<div>

- **Software 1.0 makes *deductive* inferences, software 2.0 makes *inductive* inferences!**
- **Statistics *estimates* distributions, probability *evaluates* them!**
- **Language modeling is self-supervised classification!**
- **Probability is the ratio of trials that result in the outcome *to* the number of trials carried out! (1.2.1.1)**
- **Information is inverse probability! (1.2.3.1)**
- **Perfect compression *is* (equally likely) random noise!**
- **The logarithm of the probability *is* the *continuous number* of bits needed to encode an outcome! (1.2.3.2)**
- **Entropy is the limit of compression!**

</div>
</div>

Following on the previous chapter's further reading of [(Jaynes 2003)]() to better understand,
**stochastic** modeling's **product rule** and **sum rule**,
see [The Elements of Learning (Hastie et al., 2009)]() Chapter 2. Overview of Supervised Learning
to understand more deeply that the central goal of statistical machine learning is **function approximation**,
which we referenced in this chapter with [Statistical Modeling: The Two Cultures (Breiman 2011)](https://www2.math.uu.se/~thulin/mm/breiman.pdf).

For more on non-parametric histograms like **N-grams**, see [Foundations of Statistical Natural Language Processing (Manning and Schütze 1999)]() Chapter 6. Statistical Inference: n-gram Models over Sparse data [Natural Language Processing (Eisenstein 2018)]() Chapter 6.1 N-gram Language Models and [Speech and Language Processing (Jurafsky and Martin 2026)]() Chapter 3. N-gram Language Models.

For further reading on information theoretic quantities such as **information**, entropy, and perplexity used to *score* langugage models like n-grams, besides the primary and seminal papers of Claude Shannon,
see [Information Theory, Inference, and Learning Algorithms (Mackay 2003)](https://www.inference.org.uk/itprnn/book.pdf)
Chapter 1. Introduction to Information Theory, Chapter 2. Probability, Entropy and Inference, as well as Chapter 3. More about Inference. This provides the foundation for understanding the primary metric that large language models optimize for. Speaking about optimization, we are now ready to transition from *counting non-parametric* probabilities with the Ngram model to *optimizing parameterized* probabilities with the Perceptron model.

<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

### 1.3 From Discrete to Dimensional Data
<small class="secnav">[$\leftarrow$ §1.2](#12-next-token-prediction-is-classification-and-compression) [$\uparrow$ Table of Contents](#table-of-contents) [§1.4 $\rightarrow$](#14-from-exact-to-approximate-solutions)</small>

> <img class="die_matrix_hug" src="./assets/die_matrix_hug.webp" alt="" style="float: left; width: 100px; margin: 0 0 -6px 0;"> In which we transition from counting non-parametric histograms to optimizing biologically inspired parametric perceptrons (corresponding to a single layer network of weights and biases) following [McCullough and Pitts in 1943](https://en.wikipedia.org/wiki/A_Logical_Calculus_of_the_Ideas_Immanent_in_Nervous_Activity), and implemented on am IBM 704 by [Rosenblatt in 1958](https://en.wikipedia.org/wiki/Perceptron) by maximizing the likelihood of Gaussian-distributed data which provides the mean squared error loss; expand our notion of the <span class="mod">Vector</span> (that is a <span class="mod">Tensor</span><sup>1</sup>) from the computer science perspective as a list of numbers to the geometric perspective as a point or coordinate in some basis; batch the evaluation of the perceptron over the entire data set with a <span class="mod">Matrix</span> <span class="mod">Vector</span> multiplication where the matrix is viewed as a matrix of data rather than a matrix applying a linear transform; and overall understanding the three step differentiable programming process of specifying a parameterized architecture; scoring it's parameters with a loss function, and optimizing such loss will carry us throughout the book;

<div class="toc">

- [1.3 From Discrete to Dimensional Data](#13-from-discrete-to-dimensional-data)
  - [1.3.1 Parameter Estimation and Design Recipe of Software 2.0](#131-parameter-estimation-and-design-recipe-of-software-20)
  - [1.3.2 The Parameterization of Software 2.0 with Linear Decision Boundaries](#132-the-parameterization-of-software-20-with-linear-decision-boundaries)
  - [1.3.3 The Scoring of Software 2.0 with Least Squares](#133-the-scoring-of-software-20-with-least-squares)
  - [1.3.4 Linear Algebra and Analytic Geometry as Array Programming](#134-linear-algebra-and-analytic-geometry-as-array-programming)
  - [1.3.5 The Optimization of Software 2.0 with Gaussian Elimination](#135-the-optimization-of-software-20-with-gaussian-elimination)
  - [1.3.6 Evaluation with Bias Variance Tradeoff](#136-evaluation-with-bias-variance-tradeoff)
  - [1.3.7 Summary](#137-summary)

</div>

#### 1.3.1 Parameter Estimation and Design Recipe of Software 2.0

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#13-from-discrete-to-dimensional-data) [§1.3.2 $\rightarrow$](#132-the-parameterization-of-software-20-with-linear-decision-boundaries)</small>

<div class="dropcap">

Neural networks although artificial, are biologically inspired by the brain in the same way that the plane is inspired by the bird.
The brain's neurons have dendrites to receive incoming signals from other neurons, synapses that strengthen or dampen such signal, and axons to carry outgoing signals to the other neurons. While the dendrites and axons serve as input and output, it is the synapses that determine the actual strength of signal. The biological neuron's synapses are mathematically modeled as a **perceptron**<span class="defnote" data-refine="perceptron">**perceptron**</span>'s **weights**<span class="defnote">**weights**</span> and **biases**<span class="defnote">**biases**</span>, and moreover,
because these weights and biases *characterize* or *determine* the function, they are called **parameters**<span class="defnote" data-refine="parameters">**parameters**</span>.
We now transition from counting the relative frequency estimate of non-parametric histograms like the Ngram to optimizing the **maximum likelihood estimate** of parametric models like the Perceptron,
known as **parameter estimation**<span class="defnote">**parameter estimation**</span>. This provides the foundation necessary for training models with millions, billions, and trillions of parameters.

</div>

We *maintain* the goal of self-supervised classification with next-token prediction,
meaning, from data, to recover some function that returns the next token as output upon passed an input sentence.
That is,

$$
L: D \to (V^{*} \to V)
$$

but now *vary* the way we model the next-token predictor $f: V^{*} \to V$.
While we will model the **classifier**<span class="defnote" data-refine="classification">**classification**</span> with the biologically inspired Perceptron, there are *three* different ways of doing so.

The first, known as a **discriminant function**<span class="defnote">**discriminant function**</span> is where we use a function that assigns a classiying **decision**<span class="defnote">**decision**</span> directly without any stochastic distribution being **inferred**<span class="defnote">**inference**</span>.
This function can be any function, in to which we'll soon use the Perceptron.
We can view the first method as not achieving the "full" potential of software 2.0,
as it will only use the dimensionality of linear algebra, and leave out the stochasticity of probability theory.

In contrast, the second and third differ by modeling the conditional distribution of the next token.
These are to the ngram model in that they do in fact express uncertainty over the next token with a random variable and it's distribution,
however, they are different becuase they *parametric* models characterized by a set of weights and biases,
unlike the whereas the *non-parametric* ngram.
The second method is known as **discriminative probabilistic model**<span class="defnote">**discriminative probabilistic model**</span> and uses any function that produces a valid conditional distribution over a vocabulary of tokens — that is, a <span class="mod">Vector</span> or <span class="mod">Tensor</span><sup>1</sup> whose scalars are non-negative and normalize to 1.
However, the third, doesn't use any arbitrary function to model the distribution.
It specifically follows the definition of the conditional from Equation [1.1.2]() and rewrites the joint with the product rule. That is,

$$
\begin{aligned}
\underbrace{p_{\cout{Y}|\cin{X}}(\cout{y}|\cin{x})}_{\text{conditional}}&\stackrel{\triangle}{=} \frac{\overbrace{p_{\cout{Y},\cin{X}}(\cout{y},\cin{x})}^{\text{joint}}} {\underbrace{p_{\cin{X}}(\cin{x})}_{\text{marginal}}} \\

&= \frac{\overbrace{p_{\cout{Y}}(\cout{y})}^{\text{prior}} \overbrace{p_{\cin{X}|\cout{Y}}(\cin{x}|\cout{y})}^{\text{likelihood}}} {\underbrace{p_{\cin{X}}(\cin{x})}_{\text{marginal}}}

\end{aligned}
$$

and is referred to as a **generative probabilistic model**<span class="defnote">**generative probabilistic model**</span> because since $p(y)$ is estimated in effort to estimate $p(y|x)$, it creates the opportunity to generate outputs $y$.

In this chapter and the next, we implement the Perceptron model using all three different methods of classification
to highlight their pros and cons.
As discriminant functions, referred to by **linear regression**<span class="defnote">**linear regression**</span>, in [§1.3.2 The Parameterization of Software 2.0 with Linear Decision Boundaries](#132-the-parameterization-of-software-20-with-linear-decision-boundaries).
As discriminative probabilistic models, referred to by **logistic regression**<span class="defnote">**logistic regression**</span>, in [§1.4.1 Perceptron Redux with Discriminative Probabilistic Models](#141-perceptron-redux-with-discriminative-probabilistic-models).
As generative probabilistic models, referred to by **naive bayes**<span class="defnote">**naive bayes**</span>, in [§1.4.2 Perceptron Redux Two with Generative Probabilistic Models](#142-perceptron-redux-two-with-generative-probabilistic-models).
Before that, we introduce the definition of the Perceptron model along with the a general three step process for **differentiable programming**<span class="defnote">**differentiable programming**</span><span class="sidenote-number"></span><span class="sidenote">*See [(Plotkin 2018)](https://www.youtube.com/watch?v=xdINqzLNnwo) and [(Lecun 2018)](https://www.facebook.com/yann.lecun/posts/10155003011462143)*</span> of neural networks
here in [§1.3.1 Parameter Estimation and Design Recipe of Software 2.0](#131-parameter-estimation-and-design-recipe-of-software-20).
This process will be reused throughout our incremental complexification of model architecture from perceptrons all the way to transformers.

Let us now introduce the biologically inspired artificial neuron more carefully. A circuit for the **perceptron** <span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS229: Machine Learning Lecture 3](https://www.youtube.com/watch?v=HZ4cvaztQEs&list=PLA89DCFA6ADACE599&index=3)*</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [CMU 10-715 Machine Learning Lecture 2 Perceptron](https://www.youtube.com/watch?v=ekZ9MoOOiR4&list=PL4YhK0pT0ZhWBzSBkMGzpnPw6sf6Ma0IX&index=2)*</span> is illustrated in Figure 1.1.3.1. Now, *rather* than produce the <span class="okabe-orange">output $p(y|x^{(1)}, \dots, x^{(t)})$</span> with a stochastic matrix containing probabilities estimated by *counting relative frequencies* like the Ngram on the left, the perceptron produces it by passing the <span class="okabe-blue">input $\mathbf{x}$</span> into the <span class="okabe-green">sum $\sum$ and squashing functions $\sigma$</span> with the sum being configured — in this case weighted — with <span class="okabe-purple">parameters $w$ and $b$</span> that are *scored and optimized*.
That is, $f(\cin{\mathbf{x}}) = \cfun{\sum_{i=1}^{d+1}}\cparam{w_i}\cin{x_i}$. We can view the Perceptron as adding a layer of indirection between the blue input and orange output with green machinery configured by purple parameters. Parameters determining the output of a model is the fundamental difference between a non-parametric and parametric model.

<div class="full-bleed">
<div class="dual">

<img class="conditional" src="./assets/conditional.webp" alt="" style="display: block; margin: 0 auto;">
<img class="neuron" src="./assets/neuron.webp" alt="">

</div>
</div>
<small>Figure 1.1.3.1</small>

<div class="wrap-fig">
<img class="neuron_linreg" src="./assets/neuron_linreg.webp" alt="" style="height: 128px">
<small><em>Figure 1.1.3.1</em></small>
</div>

This is an example of using the perceptron as a *discriminative probabilistic model* since it produces a non-negative number, making it a valid probability. *However*, we start with an even more simplified Perceptron. **That is, as a *discriminative function***. This means that the perceptron will directly output a next token classification given an input sentence without expressing any uncertainty with an inferred probability of the next token. This looks like is modifying the perceptron to only take the <span class="okabe-green">sum $\sum$</span> of <span class="okabe-blue">$\mathbf{x}$</span> with <span class="okabe-purple">parameters $w$ and $b$</span> (Figure 1.1.3.1),
which produces a real-valued scalar <span class="okabe-orange">$y$</span>.
This then begs the question:

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **How is the perceptron taking in vectors $\R^{|V|}$ directly,**<br> **and how does producing a scalar $\R$ perform a classification?** <br style="clear: both;">

We answer that shortly in [§1.3.2 The Parameterization of Software 2.0 with Linear Decision Boundaries](#132-the-parameterization-of-software-20-with-linear-decision-boundaries),
expanding the use of the <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor`
from programming with *stochasticity* to programming with *dimensionality* as well.
For now, as a discriminant function, the Perceptron is a weighted sum of $x_{i}$'s and $w_{i}$'s (with $d = |V|$ of each),
which trivially transliterates to a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;"> `borscht.sum()`

<div class="dual">

$$

\begin{aligned}
f: \R^{|V|} &\to \R \\
\cin{\mathbf{x}}&\mapsto \cparam{w_1}\cin{x_1} + \cdots \cparam{w_d}\cin{x_d} + \cparam{b} \\
                         &= (\cfun{\sum \limits_{i=1}^{d}}\cparam{w_i} \cin{x_i}) + \cparam{b} \\
\end{aligned}

$$

{{#nb foo.ipynb}}

</div>

where the bias <span class="okabe-purple">$b$</span> is folded into the weighted sum by prepending <span class="okabe-purple">$b$</span> and $1$ into <span class="okabe-purple">$w_0$</span> and <span class="okabe-blue">$x_0$</span> respectively,
subsequently updating the dimension from $d$ to $d+1$.
Pause for a moment to really take in how surprisingly *simple* the most fundamental unit of the neural network is!
Moreover, because the dataset $d$ of input-output pairs $\{(\cin{\mathbf{x}^{(i)}}, \cout{\mathbf{y}^{(i)}})\}_{i=1}^{n}$ is *fixed*,
what truly determines the *value* of the Perceptron are it's *parameters* of weights and biases.
For this reason, we denote $f$ as $f_{\cparam{w},\cparam{b}}$, or $f_{\theta}$ where $\theta:=\{\cparam{w},\cparam{b}\}$,
and subsequently, the type of the function $f$ is modified to not only take in an input sentence $x$ but also a parameter $\theta$.
That is,

<div class="dual">

$$
f: (V^{*} \to V)
$$

$$
f_{\theta}: (\Theta \times V^{*}) \to V
$$

</div>

However, note that passing in $\theta$ as an argument on every evaluation of the function is cumbersome
since, *after* we find a good set of parameters $\theta$, they do *not* change<span class="sidenote-number"></span><span class="sidenote">*Unlike the human brain, which is constantly being reconfigured and rewired by experience! This is an open problem which many researchers believe is crucial towards the next unlock in artificial intelligence capability. For one of the first benchmarks, see [(Asawa et al., 2026)](https://arxiv.org/pdf/2606.05661)*</span>.
Rather, what we would prefer is to instantiate the function with parameters *once*,
and then evaluate such function whenever we needed to predict the next token.
When we prompt a model like GPT-2, we only need pass the input sentence on each sampling, rather than it's weights.
The solution to this is to change the type of $f$ to

$$
f_{\theta}: \Theta \to (V^{*} \to V)
$$

which we can **partially apply**<span class="defnote">**partially apply**</span> by passing in $\theta$ as input, and receive the next-token predicting function
$V^{*} \to V$ itself. In other words, we have **curried**<span class="defnote">**curried**</span> the type into a **higher order function**<span class="defnote">**higher order function**</span> which can return a function, namely the next-token predictor.
Transliterating the curried Perceptron to <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`, we have

<div class="dual">

$$
\begin{aligned}
&\begin{aligned}
f_{\theta}: \Theta &\to (\R^{d+1} \to \R)\\
\cparam{\theta} &\mapsto (\cin{\mathbf{x}} \mapsto \cfun{\sum \limits_{i=1}^{d+1}}\cparam{w_i} \cin{x_i})
\end{aligned} \\[1em]

&\text{Let $d$ be 3 and let $\theta$ and $\mathbf{x}$ be random}\\
&\begin{aligned}
f^{*}&\gets f(\cparam{\theta}) \\
\cout{y} &\gets f^{*}(\cin{\mathbf{x}})
\end{aligned}
\end{aligned}
$$

{{#nb 1.3_perceptron_borscht.ipynb:perceptron}}


</div>

where $f^{*}\gets f(\theta)$ is the first evaluation with $f^{*}$ denoting the next-token predictor $f:V^{*}\to V$, and $y \gets f^{*}(x)$ is the second,
corresponding to the Python's class [`__init__`](https://docs.python.org/3/reference/datamodel.html#object.__init__) and [`__call__`](https://docs.python.org/3/reference/datamodel.html#object.__call__) methods respectively.


<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/l-9ALe3U-Fg?si=4ixtdo0Bcm9zYobz"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>


Because the model is characterized or determined by parameters $\theta$,
such **parameters must be estimated**<span class="defnote">**parameter estimation**</span> from the dataset $d:=\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{n}$. The way this is achieved is to **score** the quality of parameters with a measure known as the **loss function**<span class="defnote">**loss function**</span>,
and subsequently find the parameters that **optimize**<span class="defnote">**optimization**</span> such objective, a process denoted by $\argmin$.
This is similar to [§1.2.3 The Scoring of Software 2.0 with Entropy](#123-the-scoring-of-software-20-with-entropy), which scored the quality of the Ngram model based on how well it was able to compress via perplexity.
So the problem of finding a *good* model reduces itself to finding a *good* set of parameters measured by the loss, which consists of general three step process which we call the **Design Recipe 2.0**<span class="defnote">**Design Recipe 2.0**</span><span class="sidenote-number"></span><span class="sidenote">*See the [original Software 1.0 Design Recipe](https://docs.racket-lang.org/htdf/index.html)*</span>
which we turn to on each introduction of a new model architecture:

<div class="dual">

$$
\begin{aligned}
&\mathscr{L}(\theta) := \overbrace{\ell(\hat{y}, y)}^{\text{step two}} \circ \underbrace{f_{\theta}(x)}_{\text{step one}} \\
\underbrace{ \underset{\theta} \argmin}_{\text{step three}} \, &\mathscr{L}(\theta)
\end{aligned}
$$

<div>

1. *parameterize* the architecture with $f_{\theta}$
2. *score* parameters with $\ell(\hat{y}, y)$
3. *optimize* the score with $\argmin \mathscr{L}(\theta)$

</div>

</div>

The goal of the researcher then is to find better ways to parameterize $f_{\theta}$
which are called **inductive biases**<span class="defnote">**inductive biases**</span>.
We can see how the essence of software 2.0 differs quite a lot from that of software 1.0,
namely that progress isn't made by implementing more and more lines of code, but rather,
finding better and better approximations of the function for the phenomena of intelligence.
That is, artificial intelligence is closer to the aspiration of a science by requiring many **experiments**<span class="defnote">**experimental science**</span> and **theory**<span class="defnote">**theoretical science**</span> building.

#### 1.3.2 The Parameterization of Software 2.0 with Linear Decision Boundaries
<small class="secnav">[$\leftarrow$ §1.3.1](#131-parameter-estimation-and-design-recipe-of-software-20) [$\uparrow$ Table of Contents](#13-from-discrete-to-dimensional-data) [§1.3.3 $\rightarrow$](#133-the-scoring-of-software-20-with-least-squares)</small>

<div class="dropcap">

Perceptrons, which consist of parameters *weights* and *biases* are the foundational unit of the neural network.
*Parameterizing* the architecture with a *Perceptron* is the first of three steps in a process we call the Design Recipe 2.0. The second step, is to score it's parameters. And the third, to optimize the score. However, before we proceed to step two,
let us understand even *with* a good set of estimated parameters (that is after scoring and optimizing them),
*what* does the perceptron even do? For that, we need to expand our vocabulary of continuous mathematics which only consists of probability theory to also include *analytic geometry*, a concrete instance of the abstract language of *linear algebra*.

</div>


<img class="mat_returns_to_die" src="./assets/mat_returns_to_die.webp" alt="" style="display: block; margin: 0 auto;">

Recall that in [§1.1.2 Probability as Array Programming](#112-probability-as-array-programming) we introduced the notion of <span class="mod">Vector</span> *as* a list — similar to the vector data structure in Scheme, C++, and Rust —
and saw how probability could be viewed *as* array programming, namely with flat arrays (i.e <span class="mod">Tensor</span><sup>1</sup>'s)
as long as it's numbers were non-negative and normalized to 1.

<div class="dual">

<div>

$$
\begin{aligned}
&\mathbf{p} \in \R^{n} \\
&p: \N \to \R \\
&\texttt{p} = \texttt{borscht.full(d, 1/d)}
\end{aligned}
$$

</div>

<div>

$$
\begin{aligned}
&\mathbf{P} \in \R^{n\times n} \\
&P: \N \times \N \to \R \\
&\texttt{P} = \texttt{borscht.full((d1,d2), 1/(d1*d2))}
\end{aligned}
$$

</div>

</div>

We now *expand* the notion of <span class="mod">Vector</span><span class="defnote" data-refine="vector">**vector**</span> to not only be viewed *as* rank-1 arrays, but also *as* **points**, or **arrows** in some **space**<span class="sidenote-number"></span><span class="sidenote">*Following Descartes [La Géométrie (1637)](https://absinthe.tuxfamily.org/openmathdep/geometry_analytic/The_Geometry-Descartes.pdf) and contemporaneously Fermat's [Ad locos planos et solidos isagoge (1637)](https://archive.org/details/variaoperamathe00ferm/page/n21/mode/2up) (Introduction to Plane and Solid Loci), popularized by Van Schooten's Latin translation and commentary (1649) in which they unified algebra and geometry by describing points in space with coordinates, and vice versa. This Fermat is the same Fermat who helped developed the ideas of probability theory!*</span>.
Visually, the spaces that humans can *see* are one dimensional **lines**<span class="defnote">**line**</span> $\R$,
two dimensional **planes**<span class="defnote">**plane**</span> $\R^2$, and three dimensional **space**<span class="defnote">**space**</span> $\R^3$. When we use vectors with support in $\R^{|V|}$, we can revert back to viewing them as arrays, with the awareness that it represents some higher dimensional "space".
Note how Figure 1.3.2 contrasts with that of Figure 1.1.1. Because we are only dealing with vectors $\R^{|V|}$, the 1D line, 2D plane, and 3D Euclidean space is represented with rank-1 arrays (<span class="mod">Tensor</span><sup>1</sup>)! That is, dimension is *not* the same as rank!

Geometrically, while points and arrows can be <span class="defnote">**coordinate-free**</span>**coordinate-free**, the moment we describe them with <span class="defnote">**axes**</span>**axes**, points and arrows are describes with <span class="defnote">**coordinates**</span>**coordinates** *with respect* to those axes. 
That is, the coordinate (3,4) is located 3 units in the horizontal direction of the x-axis,
and 4 units in the vertical direction of the y-axis. This x-y axis is known as
the <span class="defnote">**standard basis**</span>**standard basis**.
When we conceptualize the coordinate as the tip of an arrow, we view the arrow's tail rooted at the origin.

<img class="spaces" src="./assets/spaces.webp" alt="" style="display: block; margin: 0 auto;">
<small>Figure 1.3.2</small>

Returning to the Perceptron, the mathematical model of the neuron that maps a vector to a real number:

<div class="dual">

$$

\begin{aligned}
f: \R^{|V|} &\to \R \\
\cin{\mathbf{x}}&\mapsto \cfun{\sum \limits_{i=1}^{d+1}}\cparam{w_i} \cin{x_i} \\
\end{aligned}

$$

{{#nb foo.ipynb}}

</div>

what we *mean* is that the domain and codomain of $\R^{|V|}$ and $\R$ should be respectively viewed as $|V|$-dimensional space, and the real number line.

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Vectors can be viewed as lists *and* points!**<br>**Dimension is *not* rank!** <br style="clear: both;">

While viewing vectors as points gets us one step closer,
even assuming that $w$ is *good* estimated parameter (after scoring and optimizing them),
**how is the perceptron function performing a classification like the Ngram model?**

We'll start with the Perceptron's domain of $\R^{|V|}$, followed by it's codomain $\R$.

**Perceptron Input: $\R^{|V|}$**

Recall the Ngram model maps words from a vocabulary, to their indices, then their probabilities, back to their indices, and finally, back to the words themselves.
In contrast to the Ngram's stochastic matrix taking in indices, the Perceptron takes in vectors.
That is,

<div class="dual">

$$

P: \N \to \Delta^{|V|}

$$

$$
f: \R^{|V|} \to \R
$$

</div>

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **One-hot vectors are localist representations!**<br>**Adding two of them is meaningless!** <br style="clear: both;">


<div class="wrap-fig">
<img class="onehot" src="./assets/onehot.webp" alt="" style="height: 200px; width: 317px; object-fit: cover;">
<small><em>Figure 1.3.2.1</em></small>
</div>

With the overall perceptron, we *continue* to map words from their string representation to their positional indices, however, there is an additional transformation of the input from $\N$ to $\R^{|V|}$ thereafter.
The simplest idea is to transliterate the index from it's discrete representation, to a continuous one.
That is, to **embed**<span class="defnote" data-refine="embedding">**embedding**</span> the position index $i \in \N$
to a $|V|$-dimensional vector (i.e $d$ is set to $|V|$) with **all entries set to 0 *except* for the $i$'th dimension which is set to 1**<span class="defnote">**one-hot vector**</span>.

<div class="wrap-fig">
<img src="./assets/discriminant_onehot_dark.webp" alt="" style="height: 220px">
<small><em>Figure 1.3.2.2</em></small>
</div>

One-hot vectors are known as a **localist representation**<span class="defnote">**localist representation**</span> of
a word, where each word's meaning is represented by itself in isolation without regard to the whole lanugage of English as a whole. For instance, adding two one-hot vectors is *meaningless* or *non-sensical*, since any vector with more than one non-zero entry is undefined. The final series of representational transformations of the input then looks like Figure 1.3.2.1,
where the corresponding function in `borscht` is [`borscht.nn.functional.one_hot(tensor, num_classes=-1)`]() which takes a `LongTensor` with index values of shape `(*)` and returns a tensor of shape `(*, num_classes)`.

<div class="dual">

$$
\begin{aligned}
f: V^{*} &\to V \\
x &\mapsto I^{-1} \circ E \circ I(x)

\end{aligned}
$$

```python
import borscht
import borscht.nn.functional as F

X = borscht.Tensor([0, 1, 2, 3])
X_BV = F.one_hot(X)

```

</div>

Because of the inherent difficulty to visualize vectors $\mathbf{x}$ that have support in high dimensional spaces $\R^{|V|}$ where $|V|$ is greater than 3, we will start with an example of vectors in $\R^2$.
Let us consider a simplified language model setting where the goal is to perform binary classification
with a *context* or history of length 1 on a vocabulary of length 2 where $V:=[new, york]$.
When we map our words $v \in V$ to their one-hot vector representations $\cin{\mathbf{x}} \in \reals^2$ with the earlier constructed hashmap `c2i`,
the point $\cin{(1,0)^{\top}}$ for the word $\cin{\text{new}}$ is located on the $x_1$-axis and the point $\cin{(1,0)^{\top}}$ for the word $\cin{\text{york}}$ on the $x_2$-axis.
This can be seen in Figure 1.1.3.2

How would you visually determine the decision to classify?

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Pause and think!** <br style="clear: both;">

**Perceptron Output: $\R$**

<div class="wrap-fig">
<img class="discriminant_weight_bad" src="./assets/discriminant_weight_bad.webp" alt="" style="height: 256px; margin: 0 auto 0.5rem;">
<img class="discriminant_weight" src="./assets/discriminant_weight.webp" alt="" style="height: 256px;">
<small><em>Figure 1.3.2.3</em></small>
</div>

Heuristically, it would be nice if we could divide the plane into two **decision regions**<span class="defnote">**decision regions**</span> $\cout{\mathcal{R_1}}$ and $\cout{\mathcal{R_2}}$ associated with the output categories of $\cout{y=\text{york}}$ and $\cout{y=\text{new }}$ respectively.
The two decision regions would be divided by some line $l$ acting as a **decision boundary**<span class="defnote">**decision boundary**</span> determined by the Perceptron such that it *decided* the next word $\cout{\mathcal{R_1}}$ for $\cout{y=\text{york}}$ given the one hot vector $\cin{(1,0)^{\top}}$ for the word $\cin{\text{new}}$, and $\cout{\mathcal{R_2}}$ for $\cout{y=\text{new}}$ given $\cin{(1,0)^{\top}}$ for the word $\cin{\text{york}}$ — in this model organism language model with a vocabulary of two, we can imagine that it might be trying to model "new york new york". On the top of Figure 1.3.2.3 we have a line that does *not* sucessfully separate the data, whereas the one on the bottom does.

Earlier, we motivated the Perceptron $f(x) := \cfun{\sum_{i=1}^{d+1}}\cparam{w_i} \cin{x_i}$ from the historical perspective.
That is, an artificial mathematical model of the biological neuron.
It has inputs and outputs just similar to a pair of dendrites and axons.
However, it's weights, that is, the synapses, turn out to also be the definition of
the **dot product**<span class="defnote" data-refine="dot product">**dot product**</span><span class="sidenote-number"></span><span class="sidenote">*Although Lagrange was the first to __, following Clifford's Elements of Dynamic (1878), Gibbs [Elements of Vector Analysis (1881)](https://dn760104.eu.archive.org/0/items/elementsvectora00gibb/elementsvectora00gibb.pdf) and Heaviside's [Electromagnetic Theory (1893) Chapter III. The Elements of Vectorial Algebra and Analysis](https://archive.org/details/electromagnetict02heavrich/electromagnetict02heavrich/page/n3/mode/2up), popularized by Wilson's [Vector Analysis (1913)](https://upload.wikimedia.org/wikipedia/commons/0/02/Vector_analysis%3B_a_text-book_for_the_use_of_students_of_mathematics_and_physics%2C_founded_upon_the_lectures_of_J._Willard_Gibbs_.._%28IA_0479777.0001.001.umich.edu%29.pdf) in which they separated Hamilton's quaternion product (used in Maxwell's electromagnetic equations) into a scalar quantity and a three-dimensional vector, as well as their products of the dot product and cross product.*</span>, a sum of products between two vector's respective coordinates:

$$
\begin{aligned}
g: \R^{|V|} \times \R^{|V|} &\to \R \\
(\mathbf{w}, \mathbf{x}) &\mapsto \cfun{\sum \limits_{i=1}^{d+1}}\cparam{w_i} \cin{x_i} \tag{1.2.3.1}
\end{aligned}
$$

also denoted as  $\cparam{\mathbf{w}} \cdot \cin{\mathbf{x}}$ or as $\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}}$.
How does similarity help us with separating the data with a decision boundary?
Because the product evaluates the **similarity** between two vectors
— it "rewards" coordinates that are 1. both larger and 2. share the same sign,
we'd like to *estimate* a weight vector that produces *different* dot products for the two one-hot vectors:

$$
\begin{aligned}
\cin{\underbrace{\begin{bmatrix} 1 \\ 0 \end{bmatrix}}_{\text{new}}} \cfun{\cdot}
\cparam{\begin{bmatrix} 1 \\ 1 \end{bmatrix}} &= 1 &\qquad
\cin{\underbrace{\begin{bmatrix} 0 \\ 1 \end{bmatrix}}_{\text{york}}} \cfun{\cdot}
\cparam{\begin{bmatrix} 1 \\ 1 \end{bmatrix}} &= 1 &\qquad
\htmlClass{mark-bad}{\boldsymbol{\times}} \\[1em]
\cin{\underbrace{\begin{bmatrix} 1 \\ 0 \end{bmatrix}}_{\text{new}}} \cfun{\cdot}
\cparam{\begin{bmatrix} 1 \\ -1 \end{bmatrix}} &= 1 &\qquad
\cin{\underbrace{\begin{bmatrix} 0 \\ 1 \end{bmatrix}}_{\text{york}}} \cfun{\cdot}
\cparam{\begin{bmatrix} 1 \\ -1 \end{bmatrix}} &= -1 &\qquad
\htmlClass{mark-good}{\checkmark}
\end{aligned}
$$

In the top row with the weight vector $w$ set to $\cparam{(1,1)^{\top}}$,
we see that evaluating the dot product does **not** differentiate, discriminate, or more precisely, *separate*
the two one-hot input vectors. Both computations evaluate to 1. In contrast, the bottom row
with $w$ being $\cparam{(1,-1)^{\top}}$ **does**!
They have *different* signs.
We can then use this measure of similarity between two coordinates with the dot product to implicitly define decision boundary
rather than explicitly defining it as an equation of a line.

However, while the two vectors are differentiated within $\R$, recall that a classifier at the end of the day needs to make a classification in the output space — in the case of next-token prediction, $V$.
So, we compose $g$ with a final function $h$ that takes the Iverson bracket<span class="sidenote-number"></span><span class="sidenote">*See <https://en.wikipedia.org/wiki/Iverson_bracket>*</span> —
york if the dot product is positive, and new if it's negative. That is,

$$
\begin{aligned}
h: \R &\to V \\
z &\mapsto
\begin{cases}
\cout{\text{york}} & \text{if } z > 0 \\
\cout{\text{new}}  & \text{if } z \leq 0
\end{cases}
\end{aligned}
$$

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **The algebraic dot product evaluates similarity with a sum of products!<br>Two vectors are more similar when they share signs and larger coordinates!** <br style="clear: both;">

<div class="wrap-fig">
<img class="lawcos_triangle" src="./assets/lawcos_triangle.webp" alt="" style="height: 350px; margin: 0 auto;">
</div>

Because we introduced vectors as lists, we were able to define the dot product
algebraically as the sum of products between their coordinates,
where intuitively speaking, the larger both coordinates, and the sharedness of the signs,
the higher the similarity that the dot product reports.

where the final Perceptron model looks like

$$f: V \xrightarrow{I} \mathbb{N} \xrightarrow{E} \htmlClass{circle-blue}{\R^{|V|}} \xrightarrow{\htmlClass{circle-split}{g_{\theta}}} \htmlClass{circle-orange}{\mathbb{R}} \xrightarrow{h} \N \xrightarrow{I^{-1}} V $$

where

$$
\begin{aligned}
I(\cin{x}) &= \texttt{c2i}[\cin{x}] \\
E(i) &= (0, \dots, 0, \underset{i}{1}, 0, \dots, 0)^{\top} \\
g(\cin{\mathbf{x}}) &= \cparam{\mathbf{w}} \cfun{\cdot} \cin{\mathbf{x}} \\
h(z) &= I^{-1}([\, z > 0 \,])
\end{aligned}
$$

Although the Perceptron was motivated by it's biological inspiration, the dimensionality of linear algebra used to model the Perceptron is far from accidental — it is deeply fundamental to software 2.0.
After generalizing discrete variables to random variables, the second core pillar of **software 2.0**<span class="defnote" data-refine="software20">**software 2.0**</span> is to generalize discrete data to dimensional data. We will soon see how the Multilayer Perceptron are *grown* and *automatically* learn a vector representation for word meaning.

Now that we understand the Step One <span class="okabe-red recipe-step">①</span> of the Design Recipe 2.0 that the Perceptron creates a discriminative function by constructing a decision boundary with the dot product between one hot input vectors and weight parameter vector,
we are ready to *find* a good weight vector with steps two and three.

#### 1.3.3 The Scoring of Software 2.0 with Least Squares

<small class="secnav">[$\leftarrow$ §1.3.2](#132-the-parameterization-of-software-20-with-linear-decision-boundaries) [$\uparrow$ Table of Contents](#13-from-discrete-to-dimensional-data) [§1.3.4 $\rightarrow$](#134-linear-algebra-and-analytic-geometry-as-array-programming)</small>

<div class="dropcap">


Perceptrons, which consist of parameters *weights* and *biases* are the foundational unit of the neural network.
Step <span class="okabe-red recipe-step">①</span>  of the Design Recipe 2.0 is to parameterize the architecture, in this case, a discrminant function.
Doing so with a Perceptron means producing a *similarity* score by evaluating the *dot product* — algebraically, as a *weighted sum* of coordinates, and geometrically, as the product of length and angle — of the given one hot input vector with the *parameterized weight vector*, followed by separating the output space $\R^{|V|}$ into $|V|$ *decision regions* with a *decision boundary* via Iverson bracket. Let us now proceed to Step <span class="okabe-red recipe-step">②</span> and Step <span class="okabe-red recipe-step">③</span> of the Design Recipe 2.0. That is, *scoring* the weight vector parameter $w$ followed by *optimizing* the score.

Recall that we completed Step <span class="okabe-red recipe-step">①</span> of the Design Recipe
by parameterizing next-token prediction with similarity via the Perceptron's dot product, in which we maintain the algebraic formulation. That is,

<div class="dual">

$$
\begin{aligned}
g_{\theta}: \R^{|V|} &\to \R \\
   \mathbf{x} &\mapsto \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}}
\end{aligned}
$$

{{#nb 1.3_perceptron_borscht.ipynb:perceptron}}

</div>

where $\theta:=\{\mathbf{w}\}$.
But currently our Perceptron produces random outputs.
We *could* manually set the weight vector parameter to $(1,-1)^{\top}$ based off visual inspection, however, this is clearly intractable in higher dimensional spaces in which we cannot easily see.
For this, we need to move on to step <span class="okabe-red recipe-step">②</span> of Design Recipe 2.0, namely, scoring the quality or goodness of the Perceptron's weight vector $\cparam{\mathbf{w}}$.
However, recall that the entire classifier from input space to output space $f: V^{*} \to V$
had the following form:


$$f: V \cin{\xrightarrow{I}} \mathbb{N} \cin{\xrightarrow{E}} \htmlClass{circle-blue}{\R^{|V|}} \xrightarrow{\htmlClass{circle-split}{g_{\theta}}} \htmlClass{circle-orange}{\mathbb{R}} \cout{\xrightarrow{h}} \N \cout{\xrightarrow{I^{-1}}} V $$

we note that *because* $g$ is the only function with a *parameter*, that is, a Perceptron which evaluates the similarity of the input one-hot vector with the parameterized weight vector via dot product (i.e $g_{\theta}(\mathbf{x}) = \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}}$), is it **only** and **solely** the function $g_{\theta}$ into which we apply the Design Recipe 2.0 *to*. With color-coding on, we see how $g_{\theta}$ is the primary mechanism in which the classifier discriminates an input into an output category, while the other functions are responsible for the encoding and decoding the representation
— that is, their behavior does *not* vary with respect to any parameters $\theta$.
So, with that said, we now apply the Design Recipe 2.0 to $g_{\theta}$. That is,

</div>

<div class="dual">

$$
\begin{aligned}
&\mathscr{L}(\theta) := \overbrace{\ell(\hat{y}, y)}^{\text{step two}} \circ \underbrace{g_{\theta}(x)}_{\text{step one}} \\
\underbrace{ \underset{\theta} \argmin}_{\text{step three}} \, &\mathscr{L}(\theta)
\end{aligned}
$$

<div>

- [x] *parameterize* the architecture with $g_{\theta}$
- [ ] *score* parameters with $\ell(\hat{y}, y)$
- [ ] *optimize* the score with $\argmin \mathscr{L}(\theta)$

</div>

</div>

where the per-example score $\ell(y, \hat{y})$ is a function that maps the expected output and the actual output to a real number, and the overall-dataset score $\mathscr{L}$ is the function that maps the singular parameter $\theta$ to a real number, which we take to be the *average of the per-example score*.
Since we have chosen to parameterize the architecture with a Perceptron with Step One <span class="okabe-red recipe-step">①</span> of the Design Recipe, we have
that

<div class="dual">

$$
\begin{aligned}
\ell: \overbrace{\R \times \R}^{\mathcal{Y} \times \mathcal{Y}} &\to \R \\
      (\cout{y^{(i)}}, \cparam{\mathbf{w}^{\top}}\cin{\mathbf{x}^{(i)}}) &\mapsto \square
\end{aligned}
$$

$$
\begin{aligned}
\mathscr{L}: \overbrace{\R^{|V|}}^{\Theta} &\to \R \\
      \cparam{\mathbf{w}} &\mapsto \frac{1}{n}\sum_{i=1}^{n} \ell\big(\cout{y^{(i)}}, \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}}\big)
\end{aligned}
$$

</div>

where $\hat{y}:= g_{\theta}(\mathbf{x}) = \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}}$.
Moreover, we denote the *specific* input-output pair we are dealing with from the dataset
$d:=\{(\cin{x^{(i)}},\cout{y^{(i)}})\}_{i=1}^{n}$.
So, what should the per-example score $\ell$ map the expected output with the actual output to?
In short, it's squared error or distance, and thus the overall-dataset score is **mean squared errors**<span class="defnote">**mean squared errors**</span>, which trivially transliterates to <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`. That is,

<div class="dual dual-gutter">

$$
\begin{aligned}
\ell: \R \times \R &\to \R \\
(\cout{y^{(i)}}, \cparam{\mathbf{w}^{\top}}\cin{\mathbf{x}^{(i)}}) &\mapsto \big(\cout{y^{(i)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}}\big)^2 \\[1.5em]
\mathscr{L}: \R^{|V|} &\to \R \\
\cparam{\mathbf{w}} &\mapsto \frac{1}{n}\sum_{i=1}^{n} \ell\big(\cout{y^{(i)}}, \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}}\big) \\
&\mapsto \frac{1}{n}\sum_{i=1}^{n} \big(\cout{y^{(i)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}}\big)^2
\end{aligned}
$$

{{#nb 1.3_perceptron_borscht.ipynb:L}}

</div>

Before we understand *why* per-exmaple squared error and thus mean squared error for the entire data,
let us first understand *what* Step <span class="okabe-red recipe-step">②</span> of the Design Recipe is even doing in the first place.
Consider Interactive Figure 1.3.3.1:

<div class="gdot" data-h1="york" data-h2="york">
<div class="gdot-grid">
<div class="gdot-main">

$$f: V \cin{\xrightarrow{I}} \mathbb{N} \cin{\xrightarrow{E}} \htmlClass{circle-blue}{\R^{|V|}} \xrightarrow{\htmlClass{circle-split}{g_{\theta}}} \htmlClass{circle-orange}{\mathbb{R}} \cout{\xrightarrow{h}} \N \cout{\xrightarrow{I^{-1}}} V $$

<div class="gdot-inside">

$$
\begin{aligned}
\htmlClass{gdot-row1}{g_{\theta}(\cin{\mathbf{x}^{(1)}})}
&\htmlClass{gdot-row1}{{}= \htmlClass{gdot-ex1}{\cin{\underbrace{\begin{bmatrix} 1 \\ 0 \end{bmatrix}}_{\texttt{new}}}} \cfun{\cdot}
\cparam{\begin{bmatrix} \htmlClass{gdot-w1}{1.00} \\ \htmlClass{gdot-w2}{1.00} \end{bmatrix}}
= \cout{\htmlClass{gdot-z1}{1.00}} \cout{\xrightarrow{h}}
\htmlClass{gdot-ey1}{\cout{\htmlClass{gdot-h1y}{\underbrace{1}_{\texttt{york}}}\htmlClass{gdot-h1n}{\underbrace{0}_{\texttt{new}}}}} \;
\htmlClass{gdot-ok1}{\htmlClass{mark-good}{\checkmark}}\htmlClass{gdot-bad1}{\htmlClass{mark-bad}{\boldsymbol{\times}}}
\htmlClass{gdot-fix1}{\;\cout{(\underbrace{1}_{\texttt{york}})}}} \\[1em]
\htmlClass{gdot-row2}{g_{\theta}(\cin{\mathbf{x}^{(2)}})}
&\htmlClass{gdot-row2}{{}= \htmlClass{gdot-ex2}{\cin{\underbrace{\begin{bmatrix} 0 \\ 1 \end{bmatrix}}_{\texttt{york}}}} \cfun{\cdot}
\cparam{\begin{bmatrix} \htmlClass{gdot-w1}{1.00} \\ \htmlClass{gdot-w2}{1.00} \end{bmatrix}}
= \cout{\htmlClass{gdot-z2}{1.00}} \cout{\xrightarrow{h}}
\htmlClass{gdot-ey2}{\cout{\htmlClass{gdot-h2y}{\underbrace{1}_{\texttt{york}}}\htmlClass{gdot-h2n}{\underbrace{0}_{\texttt{new}}}}} \;
\htmlClass{gdot-ok2}{\htmlClass{mark-good}{\checkmark}}\htmlClass{gdot-bad2}{\htmlClass{mark-bad}{\boldsymbol{\times}}}
\htmlClass{gdot-fix2}{\;\cout{(\underbrace{0}_{\texttt{new}})}}}
\end{aligned}
$$

</div>
</div>
<div class="gdot-fig gdot-xfig"><noscript><img class="discriminant_weight_bad" src="./assets/discriminant_weight_bad.webp" alt="" style="height: 256px;"></noscript></div>
<div class="gdot-ctl"></div>
<div class="gdot-data">

$$
d = \Bigl\{ \htmlClass{gdot-d1}{\bigl(\htmlClass{gdot-dx1}{\cin{\underbrace{(1, 0)^{\top}}_{\mathstrut\texttt{new}}}},\, \htmlClass{gdot-dy1}{\cout{\underbrace{\mathstrut {+1}}_{\mathstrut\texttt{york}}}}\bigr)},\;
\htmlClass{gdot-d2}{\bigl(\htmlClass{gdot-dx2}{\cin{\underbrace{(0, 1)^{\top}}_{\mathstrut\texttt{york}}}},\, \htmlClass{gdot-dy2}{\cout{\underbrace{\mathstrut {-1}}_{\mathstrut\texttt{new}}}}\bigr)} \Bigr\}
$$

</div>
<div class="gdot-note">

From Step <span class="okabe-red recipe-step">①</span> of the Design Recipe we know parameterizing the architecture with a Perceptron evaluates the similarity between the ont-hot input vectors and the parameter weight vector with the dot product. Because the input and output pair $(\cin{x^{(i)}},\cout{y^{(i)}})$ is *fixed*, the only value that *varies* is the *parameter* $\cparam{\mathbf{w}}$ — this is also why the loss is only a function of the parameters, *not* the data.

With Step <span class="okabe-red recipe-step">②</span> of the Design Recipe which measures the quality of the parameters with a scoring function, a loss space *on* the parameter space is constructed. Notice how varying $\cparam{\mathbf{w}}$ also changes the *loss*.

</div>
<div class="gdot-lossbox">

$$
\begin{aligned}
\mathscr{L}(\cparam{\mathbf{w}})
&= \tfrac{1}{2}\Bigl[\htmlClass{gdot-t1}{\bigl(\htmlClass{gdot-ly1}{\cout{y^{(1)}}} - \cparam{\mathbf{w}}^{\top}\htmlClass{gdot-lx1}{\cin{\mathbf{x}^{(1)}}}\bigr)^2} + \htmlClass{gdot-t2}{\bigl(\htmlClass{gdot-ly2}{\cout{y^{(2)}}} - \cparam{\mathbf{w}}^{\top}\htmlClass{gdot-lx2}{\cin{\mathbf{x}^{(2)}}}\bigr)^2}\Bigr] \\
&= \tfrac{1}{2}\Bigl[\htmlClass{gdot-t1}{\bigl(\cout{1} - \cparam{w_1}\bigr)^2} + \htmlClass{gdot-t2}{\bigl(\cout{-1} - \cparam{w_2}\bigr)^2}\Bigr] \\
&= \tfrac{1}{2}\Bigl[\htmlClass{gdot-t1}{\bigl(\cout{1} - \cparam{\htmlClass{gdot-lw1}{1.00}}\bigr)^2} + \htmlClass{gdot-t2}{\bigl(\cout{-1} - \cparam{\htmlClass{gdot-lw2}{1.00}}\bigr)^2}\Bigr] \\
&= \tfrac{1}{2}\bigl[\htmlClass{gdot-t1}{\htmlClass{gdot-l1}{0.00}} + \htmlClass{gdot-t2}{\htmlClass{gdot-l2}{4.00}}\bigr] = \cfun{\htmlClass{gdot-ltot}{2.00}}
\end{aligned}
$$

</div>
<div class="gdot-fig gdot-lfig"></div>
</div>
</div>
<script type="module" src="assets/gdot/gdot-widget.js"></script>
<small>Interactive Figure 1.3.3.1</small>

> <img class="die_matrix_hug" src="./assets/die_matrix_hug.webp" alt="" style="float: left; width: 100px; margin: 0 1em 0 0;"> **For models that map d-dimensional Eucldean space to scalars,<br> we use the mean squared error (L2 loss)!** <br style="clear: both;">

Moreover, the loss is minimized when the input's are successfully linearly separated.
Said once again, we are able to find a suitable parameter based on visual inspection because the input space and parameter space are $\R^2$, but this becomes more difficult with $\R^3$, and intractable in higher dimensional spaces $\R^{|V|}$.
For a systematic procedure, we will need to proceed to step three of the Design recipe.

> <img class="nabla" src="./assets/nabla.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **The loss is minimized when the input's are succesffully linearly separated!** <br style="clear: both;">

While we could go right on ahead to step three,
before that, let us understand *why* we specifically use the mean squared error to score the parameter $\mathbf{w}$.
We will follow a derivation from a set of probabilistic *assumptions*.
Recall the *scoring* of the Ngram model in [§1.2.3 The Scoring of Software 2.0 with Entropy](#123-the-scoring-of-software-20-with-entropy), namely, by it's ability to *minimize* the *perplexity*
which was a function of *entropy* or the average *information*.
To score the Perceptron as a discriminant function, we'd like to do something similar
and score it by it's **likelihood**<span class="defnote">**likelihood**</span>
$p(d)$ — that is the probability it assigns to data.
However, recall that using the Perceptron to model next-token prediction as a discriminant function does not express any uncertainty. That is, it does not infer a probability distribution by producing a <span class="mod">Vector</span> or <span class="mod">Tensor</span><sup>1</sup>.

To reconcile this, we can *re-introduce* stochasticity by making a **modelling assumption**<span class="defnote">**modelling assumption**</span> that the output's $y$
are a function of $g_{\theta}$ *plus* some **error**<span class="defnote">**error**</span> or **noise**<span class="defnote">**noise**</span> that is **randomly distributed** according to some random variable, call it $E$. That is,

$$
\cout{y^{(i)}} := g_{\cparam{\theta}}(\cin{\mathbf{x}^{(i)}}) + \epsilon^{(i)}, \qquad \epsilon^{(i)} \sim p_{E}
$$

where the random variable $E$ is **unbiased**<span class="defnote">**unbiased**</span>, and **independant**<span class="defnote">**independant**</span>. uniquely determine the Gaussian by CLT or maximum entropy (Jaynes). disregard whether this is actually "true" or not. it's a modeling assumption that let's us make progress.
Thus, we have

$$
\begin{alignedat}{2}
         & \cout{y^{(i)}} := \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}} + \epsilon^{(i)}, \qquad \epsilon^{(i)} &&\sim \mathcal{N}(0, \sigma^2) \\
\iff\;\; & \cout{y^{(i)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}} &&\sim \mathcal{N}(0, \sigma^2) \\
\iff\;\; & \cout{y^{(i)}} &&\sim \mathcal{N}(\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}}, \sigma^2) \\
\iff\;\; & \cout{y^{(i)}}|\cin{x^{(i)}} &&\sim \mathcal{N}(\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}}, \sigma^2) \\
\iff\;\; & p(\cout{y^{(i)}}|\cin{\mathbf{x}^{(i)}}) &&= \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(\cout{y^{(i)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}})^2}{2\sigma^2}\right)
\end{alignedat}
$$

> <img class="die_matrix_hug" src="./assets/die_matrix_hug.webp" alt="" style="float: left; width: 100px; margin: 0 1em 0 0;"> **Modeling the Perceptron's noise as a random variable distributed according to a Gaussian is uniquely determined by the Central Limit Theorem!** <br style="clear: both;">

Then, the log likelihood is:

$$
\begin{aligned}
\log p(d) &= \log \prod_{i=1}^{n} p(\cout{y^{(i)}}|\cin{\mathbf{x}^{(i)}}) \\
&= \sum_{i=1}^{n} \log p(\cout{y^{(i)}}|\cin{\mathbf{x}^{(i)}}) \\
&= \sum_{i=1}^{n} \left[ \log \frac{1}{\sqrt{2\pi\sigma^2}} - \frac{(\cout{y^{(i)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}})^2}{2\sigma^2} \right] \\
&= -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{n}(\cout{y^{(i)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}})^2
\end{aligned}
$$

which turns out to be the mean squared errors.

**todo sat dec 26: negative log likelihood?**

> <img class="die_matrix_hug" src="./assets/die_matrix_hug.webp" alt="" style="float: left; width: 100px; margin: 0 1em 0 0;"> **The likelihood of the Perceptron with Gaussian-distributed noise *is* the mean squared error!** <br style="clear: both;">

Also notice how these algebraic derivations do not have a corresponding numerical computations.
We *could* use a symbolic computation system to verify our derivation,
but this derivation was made for us to understand *why* we use the mean sqaured error loss.

Thus far, we have completed step one by selecting a Perceptron, producing a *similarity* score of one input vectors with parameterized weight vectors via *dot product*, and discriminating the output space with an Iverson bracket.
Step <span class="okabe-red recipe-step">②</span> of the Design Recipe is to score the parameters.
We completed step two by using the *mean squared loss*, which we derived from the *likelihood* of data
by reintroducing stochasticity into the model with an *error* or *noise* term that was randomly distributed according to a *Gaussian* distribution.

We are now ready for the final step <span class="okabe-red recipe-step">③</span> of the Design Recipe. That is, to *optimize* the score.
For this, we need to expand our vocabulary
of continuous mathematics once again to include the approximation of *differential calculus* in addition to our existing familiarity with the dimensionality of linear algebra and the stochasticity of probability theory. However, *because* the model architecture is the Perceptron
which only consists of a linear matrix vector multiplication via dot product, the optimization will turn out to reduce
to solving a linear system of equations with linear algbera
which is a <span class="defnote">**direct method**</span>**direct optimization method**.
This will stand in contrast to the iterative methods introduced in [§1.4 From Exact to Approximate Solutions](#14-from-exact-to-approximate-solutions).

</div>

- [x] *parameterize* the architecture with $g_{\theta}$
- [x] *score* parameters with $\ell(\hat{y}, y)$
- [ ] *optimize* the score with $\argmin \mathscr{L}(\theta)$

<div class="gdot">
<div class="gdot-main">

$$f: V \xrightarrow{I} \mathbb{N} \xrightarrow{E} \htmlClass{circle-blue}{\R^{|V|}} \xrightarrow{\htmlClass{circle-split}{g_{\theta}}} \htmlClass{circle-orange}{\mathbb{R}} \xrightarrow{h} \N \xrightarrow{I^{-1}} V $$

<div class="gdot-inside dual dual-fit">

$$
\begin{aligned}
\mathscr{L}(\theta) &:= \htmlClass{lead-dst-L}{\frac{1}{n}\sum_{i=1}^{n}} \overbrace{\ell(\hat{y}^{(i)}, y^{(i)})}^{\substack{\mathclap{\displaystyle \htmlClass{lead-dst-ell}{(\cout{y} - \hat{y})^2}} \\[0.3em] \text{step two}\mathrlap{\,\htmlClass{recipe-mark mark-good}{\checkmark}}}} \circ \underbrace{g_{\theta}(x^{(i)})}_{\substack{\text{step one}\mathrlap{\,\htmlClass{recipe-mark mark-good}{\checkmark}} \\[0.3em] \mathclap{\displaystyle \htmlClass{lead-dst-g}{\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}}}} \rule[-0.8em]{0pt}{0pt}}} \\
\underbrace{ \underset{\theta} \argmin}_{\htmlClass{lead-src-w lead-orange}{\text{step three}\mathrlap{\,\htmlClass{recipe-mark mark-pending}{\textbf{?}}}} \rule[-0.6em]{0pt}{0pt}} \, \mathscr{L}(\theta) &= \htmlClass{lead-src-L lead-green}{\frac{1}{n}\sum_{i=1}^{n}} \htmlClass{lead-src-ell lead-green}{\big(\cout{y^{(i)}} - \htmlClass{lead-src-g lead-green}{\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}}}\big)^2} \\
&= \tfrac{1}{2}\Bigl[\bigl(\cout{y^{(1)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(1)}}\bigr)^2 + \bigl(\cout{y^{(2)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(2)}}\bigr)^2\Bigr] \\
&= \tfrac{1}{2}\Bigl[\bigl(\cout{1} - \cparam{w_1}\bigr)^2 + \bigl(\cout{-1} - \cparam{w_2}\bigr)^2\Bigr] \\
&= \tfrac{1}{2}\Bigl[\bigl(\cout{1} - \cparam{\htmlClass{gdot-lw1}{1.00}}\bigr)^2 + \bigl(\cout{-1} - \cparam{\htmlClass{gdot-lw2}{1.00}}\bigr)^2\Bigr] \\
&= \tfrac{1}{2}\bigl[\htmlClass{gdot-l1}{0.00} + \htmlClass{gdot-l2}{4.00}\bigr] = \cfun{\htmlClass{gdot-ltot}{2.00}}
\end{aligned}
$$

<div class="gdot-plots">
<div class="gdot-fig gdot-xfig"></div>
<div class="gdot-ctl lead-dst-w"></div>
<div class="gdot-fig gdot-lfig"></div>
</div>

</div>
</div>
</div>

<!-- Since our score of the mean squared error is the negative log likelihood, <span class="defnote">**optimization**</span>**optimizing** the score means
finding the parameter that <span class="defnote">**minimization**</span>**minimizes** the score is equivalent to <span class="defnote">**maximum likelihood estimation**</span>**maximizing the likelihood**. We will <span class="defnote">**direct optimization**</span>**directly optimize** the loss by taking it's <span class="defnote">**derivative**</span>**derivative** which measures <span class="defnote">**sensitivity**</span>**sensitivity** or <span class="defnote">**rate of change**</span>**rate of change** and setting it to zero, and solving for $\mathbf{w}$. -->

In some sense, configuring the parameter sliders is all there is to training large language models. Now, in a perfect world, after manually configuring each coordinate of $\cparam{\mathbf{w}}$ each per-example loss term $\ell(y, \hat{y})$ would be 0.

$$
(\cout{y^{(1)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(1)}})^2 \stackrel{?}{=} 0 \\
(\cout{y^{(2)}} - \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(2)}})^2 \stackrel{?}{=} 0
$$

Taking the square roots, and moving the targets y to the right hand side, and multiplying both expressions by -1 we have

$$
\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(1)}} \stackrel{?}{=} \cout{y^{(1)}} \\
\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(2)}} \stackrel{?}{=} \cout{y^{(2)}}
$$

which states the glaringly obvious: the goal of the per-example loss of $\ell$
is to make the per-example evaluation of $g$ produce the expected output from the dataset.
Because the example trivial, we know that the similarity score that $g_{\theta}$ produces for $x^{(1)}$ evaluates to 1, and without loss of generality, -1 for $x^{(2)}$.
However, rather than solving for parameters
we need to derive a *systematic algorithm* for finding the optimal parameters.

The key idea which will help us in our efforts to derive a systematic algorithm for Step <span class="okabe-red recipe-step">③</span> of the Design Recipe is by stacking the evaluations of the Perceptron $g$ together — if we expand the dot products of the weight vectors with the input vectors back into weighted sums of their coordinates, we can view both evaluations as a single <span class="defnote">**system of linear equations**</span>**system of two linear equations** with two unknowns <span class="defnote">**direct method**</span><span class="sidenote-number"></span><span class="sidenote">*All ancient civilizations knew about systems of linear equations in some form or another. The Ancient Chiense, the textbook The Nine Chapters on the Mathematical Art Chapter 8. Rectangular Arrays (10th-2nd century BCE). However, the Ancient Babylonians and Egyptians had x, the Ancient Greeks had y, the Islamics had z.*</span>.

$$
\begin{aligned}
\begin{aligned}
\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(1)}} &\stackrel{?}{=} \cout{y^{(1)}} \\
\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(2)}} &\stackrel{?}{=} \cout{y^{(2)}}
\end{aligned}
&\iff
\begin{aligned}
\cparam{w_1}\cin{x^{(1)}_1} + \cparam{w_2}\cin{x^{(1)}_2} &\stackrel{?}{=} \cout{y^{(1)}} \\
\cparam{w_1}\cin{x^{(2)}_1} + \cparam{w_2}\cin{x^{(2)}_2} &\stackrel{?}{=} \cout{y^{(2)}}
\end{aligned}
\end{aligned}
$$

More *generally*, the system will have $n$ equations and $d$ unknowns,
which directly correspond to the number of examples $n$ in the datset $\{(\cin{x^{(i)}}, \cout{y^{(i)}})\}_{i=1}^{n}$, and the dimensionality ...

$$
\begin{array}{ccc}
\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(1)}} & \stackrel{?}{=} & \cout{y^{(1)}} \\
\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(2)}} & \stackrel{?}{=} & \cout{y^{(2)}} \\
\vdots & & \vdots \\
\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(n)}} & \stackrel{?}{=} & \cout{y^{(n)}}
\end{array}
\quad\iff\quad
\begin{array}{ccccccccc}
\cparam{w_1}\cin{x^{(1)}_1} & + & \cparam{w_2}\cin{x^{(1)}_2} & + & \cdots & + & \cparam{w_d}\cin{x^{(1)}_d} & \stackrel{?}{=} & \cout{y^{(1)}} \\
\cparam{w_1}\cin{x^{(2)}_1} & + & \cparam{w_2}\cin{x^{(2)}_2} & + & \cdots & + & \cparam{w_d}\cin{x^{(2)}_d} & \stackrel{?}{=} & \cout{y^{(2)}} \\
\vdots & & \vdots & & \ddots & & \vdots & & \vdots \\
\cparam{w_1}\cin{x^{(n)}_1} & + & \cparam{w_2}\cin{x^{(n)}_2} & + & \cdots & + & \cparam{w_d}\cin{x^{(n)}_d} & \stackrel{?}{=} & \cout{y^{(n)}}
\end{array}
$$

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Minimizing a Perceptron used as a discriminant function scored with the mean squared error is equivalent to solving a system of linear equations of $n$ equations and $d$ unknowns!** <br style="clear: both;">

Although the unknown that is solve for is often denoted as $x$,
because the goal is function approximation of the Perceptron $g_{\theta}$
where the dataset $\{(\cin{{x}^{(i)}}, \cout{y^{(i)}})\}_{i=1}^{n}$ is given,
the unknown in this case is the parameter $\cparam{\mathbf{w}}$.
Before we solve for $\cparam{\mathbf{w}}$ however, let us view these systems of equations under an additional light.

If we squint our eyes and view the *entire* right hand side of scalars $\cout{y^{(i)}}$'s as a *single* column vector with support in $\R^n$, we can view the system of linear equations
as a <span class="defnote" data-refine="matrix-vector-multiplication">**matrix-vector multiplication**</span>**matrix-vector multiplication**<span class="sidenote-number"></span><span class="sidenote">*Since various systems of linear equations and their solutions were known to most if not all ancient civilizations, in some sense they were all implicitly programming with matrices. This get's especially more clearer as mathematicians derived and evaluated the determinants of these systems. However, it wasn't truly until the 19th century where matrices became standalone algebraic objects. In 1812 Biney and Cauchy contemporaneously derived the row-by-column product for determinants and in 1858 Cayley's [A Memory on the Theory of Matrices](https://www.jstor.org/stable/pdf/108649.pdf), he defined a standalone algebra of matrices. For the definition of matrix multiplication in particular, see Article 11.*</span>
(that is, a <span class="mod">Tensor</span><sup>2</sup> and a <span class="mod">Tensor</span><sup>1</sup>)
asking whether $\cin{\mathbf{X}}\cparam{\mathbf{w}}\stackrel{?}{=}\cout{\mathbf{y}}$.
This is because, from the algebraic or <span class="defnote">**row-oriented perspective**</span>**row-oriented perspective**, a matrix-vector multiplication produces an output vectorSpottis
whose entries by definition are **dot products of the *entire* input vector and the *row vectors* of the matrix**:

$$
\begin{aligned}
\operatorname{matvec}: \cin{\R^{n \times |V|}} \times \cparam{\R^{|V|}} &\to \cout{\R^{n}} \\
(\cin{\begin{bmatrix}
\rule[0.5ex]{1em}{0.4pt}\; \mathbf{x}^{(1)\top} \;\rule[0.5ex]{1em}{0.4pt} \\
\rule[0.5ex]{1em}{0.4pt}\; \mathbf{x}^{(2)\top} \;\rule[0.5ex]{1em}{0.4pt} \\
\vdots \\
\rule[0.5ex]{1em}{0.4pt}\; \mathbf{x}^{(n)\top} \;\rule[0.5ex]{1em}{0.4pt}
\end{bmatrix}},
\cparam{\begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_d \end{bmatrix}})
&\stackrel{?}{\mapsto}
\begin{bmatrix}
\cout{y^{(1)}} \stackrel{?}{=} \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(1)}} \\
\cout{y^{(2)}} \stackrel{?}{=} \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(2)}} \\
\vdots \\
\cout{y^{(n)}} \stackrel{?}{=} \cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(n)}}
\end{bmatrix}
\end{aligned}
$$

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **A system of linear equations is equivalent to a matrix-vector multiplication under the algebraic row-oriented perspective!<br>The matrix-vector product's entries are defined as the dot product of the row-vectors of the matrix and the entire column vector.** <br style="clear: both;">

Specifically, for our model organism language model with a vocabulary of 2,
evaluating $\cin{\mathbf{X}}\cparam{\mathbf{w}}$ with the hand-selected $\cparam{\mathbf{w}}:=(1,-1)^{\top}$, we have:

$$
\begin{aligned}
\cin{\mathbf{X}}\cparam{\mathbf{w}}
&= \cin{\begin{bmatrix}
\rule[0.5ex]{1em}{0.4pt}\; \mathbf{x}^{(1)\top} \;\rule[0.5ex]{1em}{0.4pt} \\
\rule[0.5ex]{1em}{0.4pt}\; \mathbf{x}^{(2)\top} \;\rule[0.5ex]{1em}{0.4pt}
\end{bmatrix}}
\cparam{\begin{bmatrix} w_1 \\ w_2 \end{bmatrix}} \\
&= \cin{\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}}
\cparam{\begin{bmatrix} 1 \\ -1 \end{bmatrix}} \\
&= \begin{bmatrix}
\cparam{(1)}\cin{(1)} + \cparam{(-1)}\cin{(0)} \\
\cparam{(1)}\cin{(0)} + \cparam{(-1)}\cin{(1)}
\end{bmatrix} && \text{[by matvec]} \\
&= \begin{bmatrix} 1 \\ -1 \end{bmatrix}
\stackrel{\checkmark}{=} \cout{\begin{bmatrix} y^{(1)} \\ y^{(2)} \end{bmatrix}}
= \cout{\mathbf{y}}
\end{aligned}
$$



While we can indeed and need to commit the algebraic row-oriented perspective of matrix-vector multiplication to memory, we can also view and define the matrix-vector multiplication from the column-oriented geometric perspective, which provides a second perspective to Step Three of the Design Recipe in addition to the earlier plot in loss space.

#### 1.3.4 Linear Algebra and Analytic Geometry as Array Programming

<small class="secnav">[$\leftarrow$ §1.3.3](#133-the-scoring-of-software-20-with-least-squares) [$\uparrow$ Table of Contents](#13-from-discrete-to-dimensional-data) [§1.3.5 $\rightarrow$](#135-the-optimization-of-software-20-with-gaussian-elimination)</small>

<div class="dropcap">

Perceptrons, which consist of parameters *weights* and *biases* are the foundational unit of the neural network.
Step <span class="okabe-red recipe-step">①</span> of the Design Recipe 2.0 is to parameterize the architecture, in this case, a discrminant function.
Doing so with a Perceptron means producing a *similarity* score by evaluating the *dot product* — algebraically, as a *weighted sum* of coordinates, and geometrically, as the product of length and angle — of the given one hot input vector with the *parameterized weight vector*, followed by separating the output space $\R^{|V|}$ into $|V|$ *decision regions* with a *decision boundary* via Iverson bracket.
Step <span class="okabe-red recipe-step">②</span> and Step <span class="okabe-red recipe-step">③</span> of the Design Recipe 2.0 is to
*score* the parameters and optimize the score.
Modeling the Perceptron with a Gaussian-distributed noise model means the *likelihood* of parameters is the *mean squared error*,
and optimizing each evaluation of the overall dataset reduces to solving a *linear system of equations* which can also be viewed as a *matrix-vector multiplication*.

</div>

**Column-oriented perspective of matrix-vector multiplication**

For this, we will need to transition from the algebraic and row-oriented perspective of <span class="defnote" data-refine="matrix-vector-multiplication">**matrix-vector multiplication**</span>**matrix-vector multiplication** to the geometric and <span class="defnote">**column-oriented perspective**</span>**column-oriented perspective**<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [MIT 18.06 Linear Algebra Lecture 1. The Geometry of Linear Equations](https://www.youtube.com/watch?v=ZK3O402wf1c&list=PL49CF3715CB9EF31D&index=1)*</span>,
which produces an output vector that is a <span class="defnote">**linear combination**</span>**linear combination**
of the *column vectors* of $\cin{\mathbf{X}}$. That is, a vector of the form

$$
\begin{aligned}
\operatorname{matvec}: \cin{\R^{n \times |V|}} \times \cparam{\R^{|V|}} &\to \cout{\R^{n}} \\
(\cin{\begin{bmatrix}
\rule[-0.25em]{0.4pt}{1em} & \rule[-0.25em]{0.4pt}{1em} & & \rule[-0.25em]{0.4pt}{1em} \\
\mathbf{x}_1 & \mathbf{x}_2 & \cdots & \mathbf{x}_d \\
\rule[-0.25em]{0.4pt}{1em} & \rule[-0.25em]{0.4pt}{1em} & & \rule[-0.25em]{0.4pt}{1em}
\end{bmatrix}},
\cparam{\begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_d \end{bmatrix}})
&\mapsto
\cparam{w_1}\cin{\begin{bmatrix} x^{(1)}_1 \\ x^{(2)}_1 \\ \vdots \\ x^{(n)}_1 \end{bmatrix}}
+ \cparam{w_2}\cin{\begin{bmatrix} x^{(1)}_2 \\ x^{(2)}_2 \\ \vdots \\ x^{(n)}_2 \end{bmatrix}}
+ \cdots
+ \cparam{w_d}\cin{\begin{bmatrix} x^{(1)}_d \\ x^{(2)}_d \\ \vdots \\ x^{(n)}_d \end{bmatrix}}
\stackrel{?}{=}
\cout{\begin{bmatrix} y^{(1)} \\ y^{(2)} \\ \vdots \\ y^{(n)} \end{bmatrix}}
\end{aligned}
$$

whose evaluation is denoted as $\cin{\mathbf{X}}\cparam{\mathbf{w}}$ using two new vector operations of <span class="defnote">**vector addition**</span>**vector addition**
and <span class="defnote">**scalar multiplication**</span>**scalar multiplication**,
which are both defined and evaluated entry-wise. That is, a linear combination is a vector that is produced by the sum of scalar multiples where

<div class="dual">

$$
\begin{aligned}
\operatorname{add}: \R^{n} \times \R^{n} &\to \R^{n} \\
(\cin{\begin{bmatrix} x^{(1)}_1 \\ x^{(1)}_2 \\ \vdots \\ x^{(1)}_n \end{bmatrix}},
\cin{\begin{bmatrix} x^{(2)}_1 \\ x^{(2)}_2 \\ \vdots \\ x^{(2)}_n \end{bmatrix}})
&\mapsto \cin{\begin{bmatrix} x^{(1)}_1 + x^{(2)}_1 \\ x^{(1)}_2 + x^{(2)}_2 \\ \vdots \\ x^{(1)}_n + x^{(2)}_n \end{bmatrix}}
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{scale}: \R \times \R^{n} &\to \R^{n} \\
(\cparam{w_1}, \cin{\begin{bmatrix} x^{(1)}_1 \\ x^{(1)}_2 \\ \vdots \\ x^{(1)}_n \end{bmatrix}})
&\mapsto \begin{bmatrix} \cparam{w_1}\cin{x^{(1)}_1} \\ \cparam{w_1}\cin{x^{(1)}_2} \\ \vdots \\ \cparam{w_1}\cin{x^{(1)}_n} \end{bmatrix}
\end{aligned}
$$

</div>

whose evaluations are denoted as $\cin{\mathbf{x^{(1)}}}+\cin{\mathbf{x^{(2)}}}$ and $\cparam{w_i}\cin{\mathbf{x^{(1)}}}$ respectively.

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **A linear combination is defined as a sum of scalar multiples!<br>The matrix-vector product is defined as the linear combination of the matrice's column vectors with the scalar entries of the weight vector.** <br style="clear: both;">

Specifically, for our model organism language model with a vocabulary of 2,
evaluating $\cin{\mathbf{X}}\cparam{\mathbf{w}}$ with the hand-selected $\cparam{\mathbf{\hat{w}}}:=(1,-1)^{\top}$, we have:

$$
\begin{aligned}
\cin{\mathbf{X}}\cparam{\mathbf{w}}
&= \cin{\begin{bmatrix}
\rule[-0.25em]{0.4pt}{1em} & \rule[-0.25em]{0.4pt}{1em} \\
\mathbf{x}^{(i)}_1 & \mathbf{x}^{(i)}_2 \\
\rule[-0.25em]{0.4pt}{1em} & \rule[-0.25em]{0.4pt}{1em}
\end{bmatrix}}
\cparam{\begin{bmatrix} w_1 \\ w_2 \end{bmatrix}} \\
&= \cin{\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}}
\cparam{\begin{bmatrix} 1 \\ -1 \end{bmatrix}} \\
&= \cparam{(1)}\cin{\begin{bmatrix} 1 \\ 0 \end{bmatrix}}
+ \cparam{(-1)}\cin{\begin{bmatrix} 0 \\ 1 \end{bmatrix}} && \text{[by matvec]} \\
&= \begin{bmatrix} 1 \\ 0 \end{bmatrix}
+ \begin{bmatrix} 0 \\ -1 \end{bmatrix} && \text{[by scale]} \\
&= \begin{bmatrix} 1 \\ -1 \end{bmatrix}
\stackrel{\checkmark}{=} \cout{\begin{bmatrix} y^{(1)} \\ y^{(2)} \end{bmatrix}}
= \cout{\mathbf{y}} && \text{[by add]}
\end{aligned}
$$

Because we have evaluated $\cin{\mathbf{X}}\cparam{\mathbf{w}}$
with the hand-selected $\cparam{\mathbf{\hat{w}}}:=\cparam{[1,-1]}^{\top}$,
under the column-oriented view, there indeed *exists* a linear combination of $\cin{\mathbf{X}}'s$ column vectors $=\cin{[1,0]}^{\top}$ and $=\cin{[0,1]}^{\top}$
that produces the batched output target vector $\cout{\mathbf{y}}=\cout{[1,-1]}$,
namely with $\cparam{\mathbf{w}}_0:=1$ and $\cparam{\mathbf{w}}_1:=-1$.
In short, we say that $\cout{\mathbf{y}}$ is in the <span class="defnote">**span**</span> $\operatorname{span}(\cin{\mathbf{x}^{(i)}_1}, \cin{\mathbf{x}^{(i)}_2})$,
where the $\operatorname{span}$ of a list of vectors is the set of all linear combinations.

Notice now that with the column-oriented perspective of matrix-vector multiplication,
we can say something interesting about the original system of linear equations
that is Step 3 of the Design Recipe:
There is a *solution* when $\cout{\mathbf{y}}$ is in the $\operatorname{span}(\cin{\mathbf{x}^{(i)}_1}, \cin{\mathbf{x}^{(i)}_2})$!

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **A system of linear equations is also equivalent to a matrix-vector multiplication under the column-oriented perspective!<br>Under this perspective, the system $\cin{\mathbf{X}}\cparam{\mathbf{w}}=\cout{\mathbf{y}}$ has a solution when<br> $\cout{\mathbf{y}} \in \operatorname{span}(\cin{\mathbf{x}^{(i)}_1}, \cin{\mathbf{x}^{(i)}_2})$!** <br style="clear: both;">

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/k7RM-ot2NWY?si=nsAft2sM8h0ubkjA"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

[Linear combinations, span, and basis vectors | Chapter 2, Essence of linear algebra (3Blue1Brown 2016)](https://youtu.be/k7RM-ot2NWY)

</div>


**Matrices as Linear Transformations**

So thus far we have our system of linear equations from Step Three of the Design Recipe,
which directly follows the choice of the Perceptron and mean squared error for Step One and Two of the Design Recipe. Also recall that every system of linear equations can be viewed as a row-oriented matrix-vector multiplication or alternatively, as a column-oriented product which is a linear combination of the column vectors.

Notice how with the column-oriented perspective of matrix-vector multiplication,
there is one step of indirection in which we $\operatorname{scale}$ $\cin{\mathbf{X}}$'s column vector's $\cin{\mathbf{x}^{(i)}_1}$ and $\cin{\mathbf{x}^{(i)}_2}$ with the scalar entries of weight vector $\cparam{\mathbf{w}}$, but after evaluating their linear combination with $\operatorname{add}$, we find that the entries of the final output vector are *equivalent* to the row-oriented matrix-vector product.
If the column-oriented perspective of $\operatorname{matvec}$ produces the same vector as the row-oriented perspective — and even with an extra step of evaluation. Then,

**What is the benefit of viewing the operation under such a light?**<br>
***The benefit is that we are invited to take on a more geometric perspective.***<br>

To do this, recall that before we started Step Three — which optimizes the mean squared error score from Step Two by viewing the per-example loss as a single equation in a system of linear equations which in turn can be viewed as a matrix-vector multiplication —
in Step One [1.3.2 The Parameterization of Software 2.0 with Linear Decision Boundaries](#132-the-parameterization-of-software-20-with-linear-decision-boundaries) we expanded the notion of <span class="mod">Vector</span> so that a <span class="mod">Tensor</span><sup>1</sup> could also be viewed as a point or arrow in space described by a coordinate (i.e a list or array of numbers!). We briefly mentioned that the coordinates of a point or arrow are *relative* to a *particular axis*. Then, we moved on and introduced the notion of similarity and defined the dot product. However, although it wasn't stated explicitly, the algebraic formulation of the dot product (that is the weighted sum of two vector's coordinates) are *also* relative to a *particular axis*. Throughout our plots, we used the standard x-y axis that runs horizontally and vertically.

Now we will describe the expanded notion of <span class="mod">Vector</span> as a coordinate that specifies a point or arrow using different language:
**a coordinate is a linear combination of standard basis vectors.**

(visual, show different axis.)

Pause for a moment to really internalize this,
because seeing how coordinate vectors themselves are simply *linear combinations* of a basis inexorably leads you to view matrices and the matrix-vector multipliction operation as *linear transformations*.

We now *expand* the notion of <span class="defnote" data-refine="matrix">**matrix**</span><span class="mod">Matrix</span> to not only be viewed as a rank-2 array (i.e a <span class="mod">Tensor</span><sup>2</sup>), but also as a <span class="defnote" data-refine="linear-transformation">**linear transformation**</span>**linear transformation**<span class="sidenote-number"></span><span class="sidenote">*Again, similar to how solving systems of linear equations meant implicitly programming with matrices, by using a matrix of a system mathematicians were all implicitly programming with linear transformations. However, it wasn't until mid 19th century where analytic geometry was extended beyond 3 dimensions with a geometric calculus. In Grassman's [A1 Die lineale Ausdehnungslehre (1844)](https://archive.org/details/newbranchofmathe0000gras/mode/2up) (Theory of Extensions) and A2 Die Ausdehnungslehre (1862), a __ was defined.*</span>

$$
\begin{aligned}
\operatorname{matvec}: \cin{\R^{n \times |V|}} \times \cparam{\R^{|V|}} &\to \cout{\R^{n}} \\
(\cin{\begin{bmatrix}
\rule[-0.25em]{0.4pt}{1em} & \rule[-0.25em]{0.4pt}{1em} & & \rule[-0.25em]{0.4pt}{1em} \\
\mathbf{x}_1 & \mathbf{x}_2 & \cdots & \mathbf{x}_d \\
\rule[-0.25em]{0.4pt}{1em} & \rule[-0.25em]{0.4pt}{1em} & & \rule[-0.25em]{0.4pt}{1em}
\end{bmatrix}},
\cparam{\begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_d \end{bmatrix}})
&{\mapsto}
\cparam{w_1}\cin{\begin{bmatrix} x^{(1)}_1 \\ x^{(2)}_1 \\ \vdots \\ x^{(n)}_1 \end{bmatrix}}
+ \cparam{w_2}\cin{\begin{bmatrix} x^{(1)}_2 \\ x^{(2)}_2 \\ \vdots \\ x^{(n)}_2 \end{bmatrix}}
+ \cdots
+ \cparam{w_d}\cin{\begin{bmatrix} x^{(1)}_d \\ x^{(2)}_d \\ \vdots \\ x^{(n)}_d \end{bmatrix}}
\stackrel{?}{=}
\cout{\begin{bmatrix} y^{(1)} \\ y^{(2)} \\ \vdots \\ y^{(n)} \end{bmatrix}}
\end{aligned}
$$

The key idea in viewing matrices as <span class="defnote" data-refine="linear-transformation">**linear transformation**</span>**linear transformations**<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [MIT 18.06 Linear Algebra Lecture 30. Linear Transformations and their Matrices](https://www.youtube.com/watch?v=Ts3o2I8_Mxc&list=PL49CF3715CB9EF31D&index=31)*</span> is to see the column vectors of the matrix $\cin{\mathbf{X}}$ *as* specifying *where* standard-<span class="defnote">**basis**</span>**basis** vectors map *to*.
For our model organism language model, this means specifying where the basis vectors of *parameter space* $\cparam{\R^{|V|}}$ map to the *observation space* $\cout{\R^n}$. Then, when the matrix-vector multiplication is applied, the input vector *scales* the new *basis* vectors.

- <span class="defnote">**linearly dependant**</span>**linearly dependant** is "redundant"
- <span class="defnote">**linearly independant**</span>**linearly independant** is not "redundant"

Intuitively, similar to how we view a mapping that passes the <span class="defnote">**vertical line test**</span>**vertical line test** as a valid function, we view any mapping that passes the <span class="defnote">**parallel-and-evenly-spaced grid test**</span>**parallel-and-evenly-spaced grid test** as a valid linear transformation.
More formally, linear combinations preserved (todo).

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> <span style="display: flow-root;">**A matrix defines a linear transformation<br>by specifying where standard basis vectors map *to*.<br><br>A matrix-vector multiplication applies the linear transformation<br> to the vector by taking a linear combination of the new basis vectors.**</span> <br style="clear: both;">

Then, with the types, similarly to the parameterized model,
we can curry the type of $\operatorname{matvec}$ into a higher order function which we then partially apply with the matrix $\cin{\mathbf{X}}\in\cin{\R^{n \times |V|}}$:

$$
\begin{alignedat}{2}
\operatorname{matvec}: \cin{\R^{n \times |V|}} &\to (& \cparam{\R^{|V|}} &\to \cout{\R^{n}})  \\
                       \cin{\begin{bmatrix}
\rule[-0.25em]{0.4pt}{1em} & \rule[-0.25em]{0.4pt}{1em} & & \rule[-0.25em]{0.4pt}{1em} \\
\mathbf{x}_1 & \mathbf{x}_2 & \cdots & \mathbf{x}_d \\
\rule[-0.25em]{0.4pt}{1em} & \rule[-0.25em]{0.4pt}{1em} & & \rule[-0.25em]{0.4pt}{1em}
\end{bmatrix}}
&\mapsto
(& \cparam{\begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_d \end{bmatrix}} &\mapsto \cparam{w_1}\cin{\begin{bmatrix} x^{(1)}_1 \\ x^{(2)}_1 \\ \vdots \\ x^{(n)}_1 \end{bmatrix}}
+ \cparam{w_2}\cin{\begin{bmatrix} x^{(1)}_2 \\ x^{(2)}_2 \\ \vdots \\ x^{(n)}_2 \end{bmatrix}}
+ \cdots
+ \cparam{w_d}\cin{\begin{bmatrix} x^{(1)}_d \\ x^{(2)}_d \\ \vdots \\ x^{(n)}_d \end{bmatrix}})
\end{alignedat}
$$

Then, we are left with a function that maps a parameterized weight vector to a batched-output vector — still via matrix-vector multiplication, simply with the matrix $\cin{\mathbf{X}}$ already applied. That is, we can view the matrix $\cin{\mathbf{X}}$ *as* a mapping $f:\cparam{\R^{|V|}} \to \cout{\R^n}$

Similar to viewing <span class="mod">Vector</span>
in [§1.1.2 Probability as Array Programming](#112-probability-as-array-programming)
to not only from the data-oriented perspective as a rank-1 array (i.e a <span class="mod">Tensor</span><sup>1</sup>)
but also the function-oriented perspective with the operation $\operatorname{index}$.
Now, <span class="mod">Matrix</span>
can also be viewed from the functional perspective with curried and partially applied $\operatorname{matvec}$! That is, the difference in the row-oriented and column-oriented perspective is also the same as the data-oriented an function-oriented ones!

<div class="full-bleed">

<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/kYB8IZa5AuE?si=y6hYygQsO7iZgSJl"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

[Linear transformations and matrices | Chapter 3, Essence of linear algebra (3Blue1Brown 2016)](https://youtu.be/kYB8IZa5AuE)

</div>

> <img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **Every system of linear equations has an associated matrix!<br>Every matrix has an associated linear transformation!<br>Matrices are *central* to linear algebra!** <br style="clear: both;">

**Consistent Systems as Linear Transformations**
- For the model organism, identity matrix linear transformation..
- shear, rotate, reflect, translate (or decide to move them into the first MLP)
- column space: set of all linear combinations of a matrice's column vectors
- null space: set of vectors

Taking the geometric perspective adds an additional plot
to help us gain insight into Step Three of the Design Recipe,
namely a plot that maps the <span class="defnote">**parameter space**</span>**parameter space** $\cparam{\R^{|V|}}$ *to* the <span class="defnote">**observation space**</span>**observation space** $\cout{\R^n}$,
in addition to the plot that maps the parametr space to the loss space $\R$.

<div class="full-bleed">
<div class="gdot gdot-ne" data-dim="2">
<div class="gdot-main">

$$f: V \xrightarrow{I} \mathbb{N} \xrightarrow{E} \htmlClass{circle-blue}{\R^{|V|}} \xrightarrow{\htmlClass{circle-split}{g_{\theta}}} \htmlClass{circle-orange}{\mathbb{R}} \xrightarrow{h} \N \xrightarrow{I^{-1}} V $$

<div class="gdot-inside">
<div class="gdot-ne-head">

$$
d = \bigl\{ (\cin{\texttt{new}}, \cout{\texttt{york}}),\, (\cin{\texttt{york}}, \cout{\texttt{new}}) \bigr\}
$$

</div>
<div class="dual dual-fit">
<div>

$$
\begin{aligned}
\mathscr{L}(\theta) &:= \htmlClass{lead-dst-L}{\frac{1}{n}\sum_{i=1}^{n}} \overbrace{\ell(\hat{y}^{(i)}, y^{(i)})}^{\substack{\mathclap{\displaystyle \htmlClass{lead-dst-ell}{(\cout{y} - \hat{y})^2}} \\[0.3em] \text{step two}\mathrlap{\,\htmlClass{recipe-mark mark-good}{\checkmark}}}} \circ \underbrace{g_{\theta}(x^{(i)})}_{\substack{\text{step one}\mathrlap{\,\htmlClass{recipe-mark mark-good}{\checkmark}} \\[0.3em] \mathclap{\displaystyle \htmlClass{lead-dst-g}{\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}}}} \rule[-0.8em]{0pt}{0pt}}} \\
\underbrace{ \underset{\theta} \argmin}_{\htmlClass{lead-src-w lead-orange}{\text{step three}\mathrlap{\,\htmlClass{recipe-mark mark-pending}{\textbf{?}}}} \rule[-0.6em]{0pt}{0pt}} \, \mathscr{L}(\theta) &= \htmlClass{lead-src-L lead-green}{\frac{1}{n}\sum_{i=1}^{n}} \htmlClass{lead-src-ell lead-green}{\big(\cout{y^{(i)}} - \htmlClass{lead-src-g lead-green}{\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}}}\big)^2} \\
&= \frac{1}{n}\bigl\|\cout{\mathbf{y}} - \cin{X}\cparam{\mathbf{w}}\bigr\|^2 \\
&= \frac{1}{n}\bigl\|\cout{\mathbf{y}} - (\cparam{w_1}\cin{\mathbf{x}_1} + \cparam{w_2}\cin{\mathbf{x}_2})\bigr\|^2 \\
&= \tfrac{1}{2}\left\|\cout{\begin{bmatrix} 1 \\ -1 \end{bmatrix}} - \left(\cparam{\htmlClass{gdot-w1}{1.00}}\cin{\begin{bmatrix} 1 \\ 0 \end{bmatrix}} + \cparam{\htmlClass{gdot-lw2}{1.00}}\cin{\begin{bmatrix} 0 \\ 1 \end{bmatrix}}\right)\right\|^2 \\
&= \tfrac{1}{2}\left\|\begin{bmatrix} \htmlClass{gdot-r1}{0.00} \\ \htmlClass{gdot-r2}{-2.00} \end{bmatrix}\right\|^2 = \cfun{\htmlClass{gdot-ltot}{2.00}}
\end{aligned}
$$

</div>
<div class="gdot-plots">
<figure class="gdot-ne-plot gdot-ne-xplot">
<div class="gdot-fig gdot-xfig"></div>
<figcaption>output space</figcaption>
</figure>
<div class="gdot-ctl lead-dst-w"></div>
<div class="gdot-ne-pair">
<figure class="gdot-ne-plot">
<div class="gdot-fig gdot-lfig"></div>
<figcaption>loss space</figcaption>
</figure>
<figure class="gdot-ne-plot">
<div class="gdot-fig gdot-cfig"></div>
<figcaption>observation space</figcaption>
</figure>
</div>
</div>
</div>
<div class="gdot-ne-geo">

$$
\begin{aligned}
\cin{X}^{\top}\cin{X}\cparam{\mathbf{w}} &= \cin{X}^{\top}\cout{\mathbf{y}} \\
\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \cparam{\begin{bmatrix} \htmlClass{gdot-w1}{1.00} \\ \htmlClass{gdot-w2}{1.00} \end{bmatrix}} &\mathrel{\htmlClass{gdot-neq}{=}\htmlClass{gdot-nne}{\neq}} \begin{bmatrix} 1 \\ -1 \end{bmatrix} \htmlClass{gdot-nok}{\;\htmlClass{recipe-mark mark-good}{\checkmark}}
\end{aligned}
$$

<p class="gdot-hint gdot-ne-hint"></p>
</div>
</div>
</div>
</div>
</div>

- Notice how we've defined the types of vector addition and scalar multiplication particurly for $\R^n$,
which stands in contrast to the earlier defined dot product for $\R^{|V|}$,
recalling that $n$ is the number of examples in our dataset, and $d$ is the size of the vocabulary.
- Although all three operations are defined more generally for any vector with support in Euclidean space,
we emphasize that in the context of the Perceptron, we use the dot product to evaluate the similarity between
a one-hot input vector and a parameterized weight vector. That is, adding two one-hot vectors was meaningless because they were localist representations that encoded the index of a word in d-dimensional space.
However, in the case of evaluating the matrix-vector product of the $n$ evaluations from the column-oriented perspective,
adding the two of the column vectors *is* meaningful.
- Returning to the original goal that is Step Three of the Design Recipe,
when we *batch* the $n$ evaluations of our chosen loss function of mean squared error from Step Two composed of our chosen architecture of the Perceptron from Step One into a single matrix-vector multiplication,
**minimizing the per-example loss is *equivalent* to minimizing the *distance* between** $\cout{\mathbf{y}}$ and $\cin{\mathbf{X}}\cparam{\mathbf{w}}$ in the observation space.

**Inconsistent Systems as Projections on Linear Transformations**

key observation, expanding the dataset, we see that y is not in the column space of X.


: use $\R^3$ as an example for a inconsistent system of linear equation
- apply gilbert strang lecnotes
- norms (via inner product)
- orthogonal
- projection
- derive normal equations of legendre/gauss via geometric perspective (lay/kolmogorov)

<img class="mat" src="./assets/mat.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> **minimizing the per-example loss is *equivalent* to minimizing the *distance* between $\cout{\mathbf{y}}$ and $\cin{\mathbf{X}}\cparam{\mathbf{w}}$ in the observation space!** <br style="clear: both;">

<div class="full-bleed">
<div class="gdot gdot-ne" data-dim="3">
<div class="gdot-main">

$$f: V \xrightarrow{I} \mathbb{N} \xrightarrow{E} \htmlClass{circle-blue}{\R^{|V|}} \xrightarrow{\htmlClass{circle-split}{g_{\theta}}} \htmlClass{circle-orange}{\mathbb{R}} \xrightarrow{h} \N \xrightarrow{I^{-1}} V $$

<div class="gdot-inside">
<div class="gdot-ne-head">

$$
d = \bigl\{ (\cin{\texttt{new}}, \cout{\texttt{york}}),\, (\cin{\texttt{york}}, \cout{\texttt{new}}),\, (\cin{\texttt{york}}, \cout{\texttt{york}}) \bigr\}
$$

</div>
<div class="dual dual-fit">
<div>

$$
\begin{aligned}
\mathscr{L}(\theta) &:= \htmlClass{lead-dst-L}{\frac{1}{n}\sum_{i=1}^{n}} \overbrace{\ell(\hat{y}^{(i)}, y^{(i)})}^{\substack{\mathclap{\displaystyle \htmlClass{lead-dst-ell}{(\cout{y} - \hat{y})^2}} \\[0.3em] \text{step two}\mathrlap{\,\htmlClass{recipe-mark mark-good}{\checkmark}}}} \circ \underbrace{g_{\theta}(x^{(i)})}_{\substack{\text{step one}\mathrlap{\,\htmlClass{recipe-mark mark-good}{\checkmark}} \\[0.3em] \mathclap{\displaystyle \htmlClass{lead-dst-g}{\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}}}} \rule[-0.8em]{0pt}{0pt}}} \\
\underbrace{ \underset{\theta} \argmin}_{\htmlClass{lead-src-w lead-orange}{\text{step three}\mathrlap{\,\htmlClass{recipe-mark mark-pending}{\textbf{?}}}} \rule[-0.6em]{0pt}{0pt}} \, \mathscr{L}(\theta) &= \htmlClass{lead-src-L lead-green}{\frac{1}{n}\sum_{i=1}^{n}} \htmlClass{lead-src-ell lead-green}{\big(\cout{y^{(i)}} - \htmlClass{lead-src-g lead-green}{\cparam{\mathbf{w}}^{\top}\cin{\mathbf{x}^{(i)}}}\big)^2} \\
&= \frac{1}{n}\bigl\|\cout{\mathbf{y}} - \cin{X}\cparam{\mathbf{w}}\bigr\|^2 \\
&= \frac{1}{n}\bigl\|\cout{\mathbf{y}} - (\cparam{w_1}\cin{\mathbf{x}_1} + \cparam{w_2}\cin{\mathbf{x}_2})\bigr\|^2 \\
&= \tfrac{1}{3}\left\|\cout{\begin{bmatrix} 1 \\ -1 \\ 1 \end{bmatrix}} - \left(\cparam{\htmlClass{gdot-w1}{1.00}}\cin{\begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix}} + \cparam{\htmlClass{gdot-lw2}{1.00}}\cin{\begin{bmatrix} 0 \\ 1 \\ 1 \end{bmatrix}}\right)\right\|^2 \\
&= \tfrac{1}{3}\left\|\begin{bmatrix} \htmlClass{gdot-r1}{0.00} \\ \htmlClass{gdot-r2}{-2.00} \\ \htmlClass{gdot-r3}{0.00} \end{bmatrix}\right\|^2 = \cfun{\htmlClass{gdot-ltot}{1.33}}
\end{aligned}
$$

</div>
<div class="gdot-plots">
<figure class="gdot-ne-plot gdot-ne-xplot">
<div class="gdot-fig gdot-xfig"></div>
<figcaption>output space</figcaption>
</figure>
<div class="gdot-ctl lead-dst-w"></div>
<div class="gdot-ne-pair">
<figure class="gdot-ne-plot">
<div class="gdot-fig gdot-lfig"></div>
<figcaption>loss space</figcaption>
</figure>
<figure class="gdot-ne-plot">
<div class="gdot-fig gdot-cfig"></div>
<figcaption>observation space</figcaption>
</figure>
</div>
</div>
</div>
<div class="gdot-ne-geo">

$$
\begin{aligned}
\cin{X}^{\top}\cin{X}\cparam{\mathbf{w}} &= \cin{X}^{\top}\cout{\mathbf{y}} \\
\begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix} \cparam{\begin{bmatrix} \htmlClass{gdot-w1}{1.00} \\ \htmlClass{gdot-w2}{1.00} \end{bmatrix}} &\mathrel{\htmlClass{gdot-neq}{=}\htmlClass{gdot-nne}{\neq}} \begin{bmatrix} 1 \\ 0 \end{bmatrix} \htmlClass{gdot-nok}{\;\htmlClass{recipe-mark mark-good}{\checkmark}}
\end{aligned}
$$

<p class="gdot-hint gdot-ne-hint"></p>
</div>
</div>
</div>
</div>
</div>
<script type="module" src="assets/gdot/normal-widget.js"></script>

---


[Dot products and duality | Chapter 9, Essence of linear algebra](https://youtu.be/LyGKycYT2v0?si=0P8dvoVnd5XK_Idq)

However, we can also lean in to the geometric perspective of vectors as points of arrows
and define the **dot product**<span class="defnote" data-refine="dot product">**dot product**</span> in terms of
**length**<span class="defnote">**length**</span> and **angle**<span class="defnote">**angle**</span>:

$$
w \cdot x \stackrel{\triangle}{=} \|w\|\|x\|\cos\theta
$$

$$
\|\bm w\|^2 = \|\texttt{new}\|^2 + \|\texttt{york}\|^2 - 2\|\texttt{new}\|\|\texttt{york}\|\cos\theta
            = \|\texttt{new}\|^2 + \|\texttt{york}\|^2 - 2\langle\texttt{new},\texttt{york}\rangle,
\quad\text{so } 2 = 1 + 1 - 0.
$$

---



#### 1.3.5 The Optimization of Software 2.0 with Gaussian Elimination

<small class="secnav">[$\leftarrow$ §1.3.4](#134-linear-algebra-and-analytic-geometry-as-array-programming) [$\uparrow$ Table of Contents](#13-from-discrete-to-dimensional-data) [§1.3.6 $\rightarrow$](#136-evaluation-with-bias-variance-tradeoff)</small>

wed dec 30
- derive row reduction
- point to NLA in chapter 2.3 (LU, QR)

<span class="defnote">**gaussian elimination**</span>**gaussian elimination**
<span class="defnote">**row reduction**</span>**row reduction**

#### 1.3.6 Evaluation with Bias Variance Tradeoff
<small class="secnav">[$\leftarrow$ §1.3.5](#135-the-optimization-of-software-20-with-gaussian-elimination) [$\uparrow$ Table of Contents](#13-from-discrete-to-dimensional-data) [§1.3.7 $\rightarrow$](#137-summary)</small>


#### 1.3.7 Summary

<small class="secnav">[$\leftarrow$ §1.3.6](#136-evaluation-with-bias-variance-tradeoff) [$\uparrow$ Table of Contents](#13-from-discrete-to-dimensional-data) [§1.4 $\rightarrow$](#14-from-exact-to-approximate-solutions)</small>

For more on the **discriminative perceptron** corresponding to **single layer networks**,
see [Elements of Statistical Learning (Hastie et al. 2009)](https://hastie.su.domains/ElemStatLearn/) Chapter 3. Linear Methods for Regression, [Deep Learning (Goodfellow et al. 2016)]() Chapter 5. Machine Learning Basics, and [Deep Learning (Bishop 2023)]() Chapter 4. Single Layer Networks: Regression. For more of a reference-type of reading, see [Probabilistic Machine Learning (Murphy 2022)](https://probml.github.io/pml-book/book1.html) Chapter 11. Linear Regression, and [Mathematics for Machine Learning (Deisenroth et al., 2020)]() Chapter 9. Linear Regression.

In terms of core mathematics for machine learning, following on the previous two chapter's further reading in probability theory and statistics of [(Jaynes 2003)]() and [(Hastie et al. 2009)]() to better understand
**stochastic** modeling's **product rule** and **sum rule**,
as well as statistical learning's **function approximation** and **information**,
we can read further on the **Gaussian** random variable and other **probability density function**'s
in  [Introduction to Probability (Bertsekas and Tsitsiklis 2003)]() Chapter 3. General Random Variables
and more on **linear transformations** of some **basis** in [Linear Algebra and it's Applications (Lay et al., 2015)]() Chapter _.

For a more formalized and conceptual presentation (and further reading of
probability theory's **distributions*8 and linear algebra's **linear transformation**,
we can jump to and [Intermezzo I.4 Probability Spaces and their Distributions]().
[Intermezzo I.3 Vector Spaces and their Linear Transformations]().

<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

### 1.4 From Exact to Approximate Solutions
<small class="secnav">[$\leftarrow$ §1.3](#13-from-discrete-to-dimensional-data) [$\uparrow$ Table of Contents](#table-of-contents) [Intermezzo One $\rightarrow$](#intermezzo-one-the-language-of-continuous-mathematics)</small>

<div class="toc">

- [1.4 From Exact to Approximate Solutions](#14-from-exact-to-approximate-solutions)
  - [1.4.1 Perceptron Redux with Discriminative Probabilistic Models](#141-perceptron-redux-with-discriminative-probabilistic-models)
  - [1.4.2 Perceptron Redux Two with Generative Probabilistic Models](#142-perceptron-redux-two-with-generative-probabilistic-models)

</div>

#### 1.4.1 Perceptron Redux with Discriminative Probabilistic Models

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#14-from-exact-to-approximate-solutions) [§1.4.2 $\rightarrow$](#142-perceptron-redux-two-with-generative-probabilistic-models)</small>

Recall from highschool that in order to find the minimum or maximum of a function,
we find the point when there is no <span class="defnote">**rate of change**</span>**rate of change** by taking the derivative and setting it to zero, and solving for the <span class="defnote">**root finding**</span>**roots** of the derivative.
While that is a <span class="defnote">**necessary condition**</span>**necessary condition** for to be a <span class="defnote">**global optimum**</span>**global optimum**
it's not a <span class="defnote">**sufficient conditions**</span>**sufficient** one, for the point can be a <span class="defnote">**local optimum**</span>**local optimum**. To ensure the optimum was global, we could ensure the <span class="defnote">**curvature**</span>**curvture** was <span class="defnote">**concave**</span>**concave** or <span class="defnote">**convex**</span>**convex** — depending on whether the goal of optimization was to minimize or maximize the funciton — by taking the second derivative and analyzing it's sign.

#### 1.4.2 Perceptron Redux Two with Generative Probabilistic Models

<small class="secnav">[$\leftarrow$ §1.4.1](#141-perceptron-redux-with-discriminative-probabilistic-models) [$\uparrow$ Table of Contents](#14-from-exact-to-approximate-solutions) <span></span></small>

<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

<div class="order-unit" data-intermezzo="one"></div>

## Intermezzo One: The Language of Continuous Mathematics

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#table-of-contents) <span></span></small>

<div class="epigraph">

While I am trying to be as precise as possible, I chose to use English rather than formal specifications for everything except syntax and lexical analysis. This should make the document more understandable to the average reader, but will leave room for ambiguities. Consequently, if you were coming from Mars and tried to re-implement Python from this document alone, you might have to guess things and in fact you would probably end up implementing quite a different language.

<span class="epigraph-source">Guido van Rossum, *The Python Language Reference*</span>

</div>

<div class="epigraph">

But then, Nicias, courage, according to this new definition of yours, instead of being a part of virtue only, will be all virtue?

<span class="epigraph-source">Socrates, in Plato’s *Laches*</span>

</div>

<div class="epigraph">

One should never try to prove anything that is not almost obvious.

<span class="epigraph-source">Alexander Grothendieck</span>

</div>

<div class="toc">

- [Intermezzo One: The Language of Continuous Mathematics](#intermezzo-one-the-language-of-continuous-mathematics)
  - [I1.1 Real Functions and their Approximations]()
    - [I1.1 Sequences]()
    - [I1.2 Limits of Sequences]()
    - [I1.3 Derivatives as Limits and Operators]()
  - [I1.2 Vector Spaces and their Linear Transformations](#i12-vector-spaces-and-their-linear-transformations)
    - [I1.2.1 Vector Spaces over Fields]()
    - [I1.2.2 Linear Combinations and Bases]()
    - [I1.2.3 Linear Maps and Matrices]()
  - [I1.3 Probability Spaces and their Distributions]()
    - [I1.3.2 Random Variables and their Distributions]()
    - [I1.3.3 Joint, Marginal, Conditional, and Bayes Rule]()

</div>

<div class="dropcap">

All throughout [Chapter 1. Self-Supervised Sequence Learning with Single Layer Networks](#1-self-supervised-sequence-learning-with-single-layer-networks), we defined various functions
which called models to approximate nature's true mapping of the input space of sentences to the outspace of tokens.
The first bigram model counted probabilities with a stochastic matrix,
and the second perceptron model discriminated with a weighted sum, but also inferred the distribution by composing the weighted sum with a squashing function.
Although these stochastic and infinitely continuous functions are not the usual deterministic and discretely finite ones we're used to implementing — with assigning bindings, controlling the flow with if statements and loops, printing to standard output —
as programmers we are comfortable with the notion of function, whether we specify one with `fn`, `fun,` `function`, or of course our dear friend `def`.
But if someone who was not as well-versed as us asks for the definition of the function as a concept itself, what is our answer?

</div>

Can we say that a function is a rule that maps one input to a unique output?<br>

Up until the 1900s, this was an acceptable definition!<br>
For bettter and for worse (for us programmers, it's often the latter), the mathematicians of the 20th century wanted a language that was more precise.
Take for example the familiar quadratic from high school — it's much simpler than a bigram's stochastic matrix or a perceptron's weighted sum.
We can write down the algebraic equation of the quadratic with pen and paper (or rather $\LaTeX$ ($\LaTeX$ code `\LaTeX`)),
computational code with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`, and also it's corresponding geometric curve with a plot

<div class="dual">

$$
\begin{aligned}
f: \R &\to \R \\
   x &\mapsto x^2
\end{aligned}
$$

{{#nb intermezzo1.ipynb:curve}}

</div>

To any mathematician whom lived before the 20th century, they would tell us that the quadratic is indeed a function.
If we asked them why, they would say, well, because it's a *rule* that passes the vertical line test — there is a *unique* output for every input.

If we ask any mathematican who comes after, they would and will tell us that all of representations above describe *a* function
— namely our long time friend the quadratic — and that the vertical line test indeed gets to the *notion* of the concept,
but it does not precisely define the *concept* of function. To illustrate this, they would take the questioning one level further,
and ask, well what does *"rule"* mean, and what does *"unique"* mean? (Notice how those two words have quotes now!)
They are not satisfied by defining the concept of a function with a machine and pencil.

As programmers learning mathematics, we can view mathematics as a universal code library riddled with Greek unicode mantained for several centuries.
There are no central maintainers, no code of conduct beyond what we can infer ourselves.
What's worse is that there is also no version management! It's one version, with a unified namespace.

And so the transition of mathematics during the 20th century can be viewed as a codebase rewrite!
Both groups of mathematicians are describing the same objects, they simply have different relationships to them.
This is like when a group of programmers with a functional-oriented bent rewrites an entire object-oriented<span class="sidenote-number"></span><span class="sidenote">*A false dichotomy but useful one for our current purposes. For instance, Python has lambdas and objects, so what category is it considered as? Take a programming language course to find out! We recommend the excellent <https://www.plai.org/>*</span> codebase riddled with mutation and other side effects.

The mathematicians rewrote their universal codebase from a **procedural style** to a **conceptual style**,
following the lead of a principal engineer named Euclid who rewrote the codebase of geometry two thousand millenium ago<span class="sidenote-number"></span><span class="sidenote">*These programmers also had architecture astronauts. They knew the abstraction of everything but the value of nothing. See <https://en.wikipedia.org/wiki/Architecture_astronaut> and <https://en.wikipedia.org/wiki/New_Math>.*</span>.
This conceptual style of mathematics looks like

Starting with assumptions called **axioms**. Then, <br>
**definining** mathematical objects using a **definitional language**, precisely describing the **what**,<br>
**stating** beliefs about such objects called **propositions**, and<br>
**proving** them using an **assertion language**, precisely describing the **why**.

---

The goal of this intermezzo is to do the same, formalizing the notions and beliefs of the mathematical objects we've been
using all throughout [Chapter 1. Self-Supervised Sequence Learning with Single Layer Networks]().

> ~~Fixed-Size Data~~ [Chapter 1. Sequence Learning with Single-Layer Networks](#1-sequence-learning) deals with ~~BSL~~ the <span class="smallcaps">NETSOR</span> language implemented by <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://github.com/j4orz/asitpofborscht) as if it were a natural language. It introduces the “basic words” of the language, suggests how to compose “words” into “sentences,” and appeals to your knowledge of algebra for an intuitive understanding of these “sentences.” While this kind of introduction works to some extent, truly effective communication requires some formal study.<br><br>
> <small>*How to Design Programs [Intermezzo 1: Beginning Student Language](https://htdp.org/2026-5-28//Book/i1-2.html)*</small>

This is going to be very frustrating for us programmers!<br>

We know that language models is next-token prediction.<br>
We know that a bigram model is a stochastic matrix.<br>
We know that a discriminative perceptron is a weighted sum that linearly separates space.<br>
We know that assuming bernouilli results in the cross-entropy loss.<br>
We know that batching them results in a linear system of equations that we can directly solve.<br>
We know that a probabilistically discrminative perceptron squashes the weighted sum into a probability.<br>

What's the purpose of defining their definitions and proving their properties?<br>
To clarify and transfer our understanding, so that we can<br>
- implement these mathematical objects computationally in [Chapter 2](#2-the-parallelized-multidimensional-array) with the [algebra](https://arxiv.org/abs/2603.02298) of [CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html)<br>
- scale deep neural networks in [Chapter 5]() with [uP parametrization]([uP](https://arxiv.org/abs/2203.03466)) and [Muon optimization]([Muon](https://kellerjordan.github.io/posts/muon/))

By the end of the Intermezzo we will have programmed no new algorithms!<br>
The only thing that changes is our understanding.<br>
That is because foundation is important when building a beautiful home.<br>

Let us now deepen our relationship<br>
with the dimensionality provided by linear transformations of vector spaces<br>
and the stochasticity provided by probability distributions of probability spaces.<br>

Deeper the rabbit hole we go.<br>

<div class="toc">

- [Intermezzo One: The Language of Dimension and Stochasticity](#intermezzo-one-the-language-of-dimension-and-stochasticity)
  - [I1.1 Vector Spaces and their Linear Transformations](#i12-vector-spaces-and-their-linear-transformations)
    - [I1.1.1 Vector Spaces over Fields]()
    - [I1.1.2 Linear Combinations and Bases]()
    - [I1.1.3 Linear Maps and Matrices]()
  - [I1.2 Probability Spaces and their Distributions]()
    - [I1.2.1 Random Variables and their Distributions]()
    - [I1.2.2 Joint, Marginal, Conditional, and Bayes Rule]()

</div>
<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

### I1.1 Real Functions and their Approximations
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#intermezzo-one-the-language-of-continuous-mathematics) [Intermezzo 1.2 $\rightarrow$](#i12-vector-spaces-and-their-linear-transformations)</small>

#### I1.1 Sequences

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#i11-real-functions-and-their-approximations) [Intermezzo 1.2 $\rightarrow$](#i12-limits-of-sequences)</small>

#### I1.2 Limits of Sequences

<small class="secnav">[$\leftarrow$ Intermezzo 1.1](#i11-sequences) [$\uparrow$ Table of Contents](#i11-real-functions-and-their-approximations) [Intermezzo 1.3 $\rightarrow$](#i13-derivatives-as-limits-and-operators)</small>

#### I1.3 Derivatives as Limits and Operators

<small class="secnav">[$\leftarrow$ Intermezzo 1.2](#i12-limits-of-sequences) [$\uparrow$ Table of Contents](#i11-real-functions-and-their-approximations) [Intermezzo 1.2 $\rightarrow$](#i12-vector-spaces-and-their-linear-transformations)</small>

### I1.2 Vector Spaces and their Linear Transformations
<small class="secnav">[$\leftarrow$ Intermezzo 1.1](#i11-real-functions-and-their-approximations) [$\uparrow$ Table of Contents](#intermezzo-one-the-language-of-continuous-mathematics) [Intermezzo 1.3 $\rightarrow$](#i13-probability-spaces-and-their-distributions)</small>

<div class="epigraph">

Linear algebra is the central subject of mathematics. You cannot learn too much linear algebra.

<span class="epigraph-source">Benedict Gross</span>

</div>

<div class="epigraph">

The introduction of numbers as coordinates is an art of violence.

<span class="epigraph-source">Herman Weyl</span>

</div>

<div class="toc">

- [I1.2 Vector Spaces and their Linear Transformations](#i12-vector-spaces-and-their-linear-transformations)
  - [I1.2.1 Vector Spaces over Fields]()
  - [I1.2.2 Linear Combinations and Bases]()
  - [I1.2.3 Linear Maps and Matrices]()

</div>

<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

#### I1.2.1 Vector Space over Fields

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#i12-vector-spaces-and-their-linear-transformations) [Intermezzo 1.2.2 $\rightarrow$](#i122-combinations-and-bases)</small>

<div class="dropcap">

Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.

</div>

(wed. oct28)

We are now ready to abstract what is common in both the computational perspective of *vectors as lists* and the geometrical perspective of *vectors as points*.
Such generalization is viewing *vectors as objects with operations of addition and scalar multiplication*.


<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/TgKwz5Ikpc8?si=oq3VcB8Mtgl_6CKX"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

[Abstract vector spaces | Chapter 16, Essence of linear algebra (3Blue1Brown 2016)](https://youtu.be/TgKwz5Ikpc8)

Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.

<div class="definition" data-title="Definition: List">

A d-length **list** for some $d \in \N$ is an ordered collection of $d$ elements, denoted by $(x_1, \dots, x_d)$ with $\LaTeX$ code `(x_1, \dots, x_d)`.

For two lists $(x_1, \dots, x_{d_1})$ and $(y_1, \dots, y_{d_2})$, we say they are **equal** if and only if $d_1 = d_2$ and $\forall i \in \{1, \dots, d_1\}, x_i = y_i$. That is, if they are the same length whose elements agree at every position.

</div>

<div class="definition" data-title="Definition: Euclidean Space">

A d-dimensional **Euclidean space** for some $d \in \N$ is the set
$$\{(x_1, \dots, x_d) : \forall i \in \{1, 2, \dots, d\}, x_i \in \mathbb{F} \}$$
denoted by $\mathbb{F}^d$ with $\LaTeX$ code: `\mathbb{F}^d`
and it's elements $(x_1, \dots, x_d)$ by $\mathbf{x}$ with $\LaTeX$ code: `\mathbf{x}`.

For some $\mathbf{x} \in \mathbb{F}^d$ and $k \in \{1, 2, \dots, d\}$, we say that $\mathbf{x}_i$ is the ith **coordinate** of $\mathbf{x}$.

</div>



<div class="definition" data-title="Definition: Vector Space">

A **vector space**

</div>

{{#lean SitpLean.Vectorspace}}


<div class="definition" data-title="Definition: Vector" data-refine="vector">

A **vector** or **point** is an element of a vector space.

</div>

<div class="theorem" data-title="Theorem: Commutativity of addition">

</div>

<div class="definition" data-title="Definition: Subspace">

A **subspace** is a

</div>





#### I1.2.2 Combinations and Bases
<small class="secnav">[$\leftarrow$ Intermezzo 1.2.1](#i121-vector-space-over-fields) [$\uparrow$ Table of Contents](#i12-vector-spaces-and-their-linear-transformations) [Intermezzo 1.2.3 $\rightarrow$](#i123-linear-maps-and-matrices)</small>

<div class="dropcap">

Spans, linear combination, linear dependance, bases

</div>

<br><br><br>

<div class="definition" data-title="Definition: Linear Combination">

A **linear combination** of a list of vectors $\mathbf{w}^{(1)}, \dots, \mathbf{w}^{(d)} \in \mathcal{V}$ is a vector of the form

$\alpha_{1}\mathbf{w}^{(1)} + \cdots + \alpha_{d}\mathbf{w}^{(d)}$

where $\alpha_{1}, \dots, \alpha_{d} \in \mathbb{F}$.

</div>

<div class="definition" data-title="Definition: Span">

The **span** of a list of vectors $\mathbf{w}^{(1)}, \dots, \mathbf{w}^{(d)} \in \mathcal{V}$ is the set of all their linear combinations:

$$
\{\alpha_{1}\mathbf{w}^{(1)} + \cdots + \alpha_{d}\mathbf{w}^{(d)} : \alpha_{1}, \dots, \alpha_{d} \in \mathbb{F} \}
$$

and is denoted by $\text{span}(\mathbf{w}^{(1)}, \dots, \mathbf{w}^{(d)})$

If $\text{span}(\mathbf{w}^{(1)}, \dots, \mathbf{w}^{(d)}) = \mathcal{V}$, we say that the list
$\mathbf{w}^{(1)}, \dots, \mathbf{w}^{(d)}$ **spans** $\mathcal{V}$.

</div>

<div class="definition" data-title="Definition: Linear Dependence">

</div>

<div class="definition" data-title="Definition: Basis">

</div>

<div class="definition" data-title="Definition: Dimension">

</div>

#### I1.2.3 Linear Maps and Matrices
<small class="secnav">[$\leftarrow$ Intermezzo 1.2.2](#i122-combinations-and-bases) [$\uparrow$ Table of Contents](#i12-vector-spaces-and-their-linear-transformations) [Intermezzo 1.3 $\rightarrow$](#i13-probability-spaces-and-their-distributions)</small>


<div class="dropcap">

Matrices are linear maps

</div>

<br><br><br>

<div class="definition" data-title="Definition: Linear Map">

A **linear map** from vector space $\mathcal{V}$ to $\mathcal{W}$ is a function $f: \mathcal{V} \to \mathcal{W}$ where $f$ satisfies

**additivity**: $\forall \mathbf{u}, \mathbf{v} \in \mathcal{V}, f(\mathbf{u}+\mathbf{u}) = f(\mathbf{u}) + f(\mathbf{v})$


**homogeneity**: $\forall \alpha \in \mathbb{F}, f(\alpha\mathbf{v}) = \alpha(f(\mathbf{v}))$

</div>

<div class="definition" data-title="Definition: Null Space">

The **null space** of a linear map $f: \mathcal{V} \to \mathcal{W}$ is the subset of $\mathcal{V}$

$$
\{\mathbf{v} \in \mathcal{V} : f(\mathbf{v}) = 0 \}
$$

denoted by $\text{null}f$


</div>

<div class="definition" data-title="Definition: Column Space">

The **column space** of a linear map $f: \mathcal{V} \to \mathcal{W}$ is the subset of $\mathcal{W}$

$$
\{f(\mathbf{v}) : \mathbf{v} \in \mathcal{V} \}
$$

denoted by $\text{range}f$

</div>

<div class="theorem" data-title="Definition: Fundamental Theorem of Linear Maps">

</div>

<div class="definition" data-title="Definition: Matrix" data-refine="matrix">

An n-by-m **matrix** is a rectangular array:

$$
\begin{bmatrix}
A_{1,1} & \cdots & A_{1,m} \\
\vdots  & \ddots & \vdots  \\
A_{n,1} & \cdots & A_{n,m}
\end{bmatrix}
$$

denoted by $A$, where $\forall i \in \{0, \dots, n\}, j \in \{0, \dots, m\}, A_{ij} \in \mathbb{F}$.

</div>

### I1.3 Probability Spaces and their Distributions
<small class="secnav">[$\leftarrow$ Intermezzo 1.2](#i12-vector-spaces-and-their-linear-transformations) [$\uparrow$ Table of Contents](#intermezzo-one-the-language-of-continuous-mathematics) <span></span></small>

> In which we

<div class="toc">

- [I1.3 Probability Spaces and their Distributions](#i13-probability-spaces-and-their-distributions)
  - [I1.3.1 Probability Spaces]()
  - [I1.3.2 Random Variables and their Distributions]()
  - [I1.3.3 Joint, Marginal, Conditional, and Bayes Rule]()

</div>

#### I1.3.1 Probability Spaces

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#i13-probability-spaces-and-their-distributions) [Intermezzo 1.3.2 $\rightarrow$](#i132-random-variables-and-their-distributions)</small>

Informally speaking, we intuitively understand the notion of a probability and a probability distribution.
That is, a probability is a number between 0 and 1 that represents the chance, likelihood, or belief of some event happening,
and a distribution is a list of such numbers.
Probability distributions come *from* the concept of **probability spaces**,
so before defining the former we must define the latter, which are **measures of the size of sets**.

<img class="probspace" src="./assets/probspace.webp" alt="" style="display: block; margin: 0 auto;">
<small>Figure I.1</small>

Figure I.1 is comprised of three components. Namely, the blue box and it's blue dots, the colored boxes, and the mapping from the colored boxes to the $[0,1]$ number line
1. the sample space $\Omega$: the set of all possible outcomes in an experiment
2. the event space $\mathcal{F}$: the set of all subsets in the sample space
3. probability law $\mathbb{P}$: a mapping from the event space to a number between 0 and 1

Conceptually speaking, the language models we've seen in [Chapter 1. Sequence Learning](#1-sequence-learning)
such as <span class="smallcaps">GPT-2</span>, the bigram model, and the logistic regression model which have type $f: \Sigma^* \to \Delta^{|\Sigma|}$
produce (on a *single evaluation*) concrete probability distributions with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html)
that come *from*
mathematically abstract probability spaces $(\Omega, \mathcal{F}, \mathbb{P})$
where the sample space $\Omega$ is the set *of words* in their vocabulary,
and their belief in a word occuring is represented by probability law $\mathbb{P}$ defined on event space $\mathcal{F}$.

> [!CAUTION]
> <img class="owl" src="./assets/owl.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> Probability spaces are usually NOT implemented with code. For instance, GPT-2, bigram models, and logistic regression models do NOT instantiate and return Python `set()`s for the sample space $\Omega$, the event space $\mathcal{F}$, nor define some function `def probability_law(event_space: set) -> float` for $\mathbb{P}$. They return a probability distributions, which we define in [Chapter I.2 Random Variables and their Distributions](#i2-random-variables-and-their-distributions). Rather, the purpose of probability spaces as a mathematical definition is conceptual clarity with  general definitions<span class="sidenote-number"></span><span class="sidenote">*Defining concepts without commiting to internal structure allows for a much broader class of objects to be considered. This is very much like type polymorphism (generics, traits, type classes), except the generality of mathematical concepts are usually "more" general than those that might be implemented with type polymorphism. For instance, this abstract definition of a probability space is generalized to cover any random experiment we'd like to model, from rolling dice, to generating language. However it's quite unusual to have a program need to progam both.*</span> and rigorous results with theorems.

Let us now precisely define each component of a probability space $(\Omega, \mathcal{F}, \mathbb{P})$,
starting with the sample space $\Omega$.

<div class="definition" data-title="Definition: Sample Space">

A **sample space** is the set of all possible outcomes in an experiment denoted by $\Omega$ ($\LaTeX$ code: `\Omega`).

</div>

<div class="example" data-title="Example 1.1: Gambling Sample Spaces">

- Consider flipping a coin. Then $\Omega := \{\text{H}, \text{T}\}$.
- Consider playing rock, paper, scissors. Then $\Omega := \{🪨, 📄, ✂ \}$.
- Consider rolling a die. Then $\Omega := \{⚀,⚁,⚂,⚃,⚄,⚅\}$.
- Consider drawing a card. Then $\Omega := \{ \\
  🂡,🂢,🂣,🂤,🂥,🂦,🂧,🂨,🂩,🂪,🂫,🂭,🂮, \\
  🂱,🂲,🂳,🂴,🂵,🂶,🂷,🂸,🂹,🂺,🂻,🂽,🂾, \\
  🃁,🃂,🃃,🃄,🃅,🃆,🃇,🃈,🃉,🃊,🃋,🃍,🃎, \\
  🃑,🃒,🃓,🃔,🃕,🃖,🃗,🃘,🃙,🃚,🃛,🃝,🃞 \\
  \}$.

</div>

<div class="example" data-title="Example 1.2 : Language Sample Space">

Consider generating a word from this very sentence.
Then, $\Omega := \{\text{a}, \text{consider}, \text{from}, \text{generating}, \text{this}, \text{sentence}, \text{very}, \text{word}\}$

</div>

So conceptually speaking, language models like GPT2, the bigram model, and the logistic regression model
of type $f: \Sigma^* \to \Delta^{|\Sigma|}$
which produce concrete distributions with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) on a *single* evaluation come from
mathematically abstract probability spaces $(\Omega, \mathcal{F}, \mathbb{P})$ where the sample space $\Omega$ is the set *of words* in their vocabulary,
and their belief in a word occuring is represented by probability law $\mathbb{P}$ defined on event space $\mathcal{F}$.


> <img class="owl" src="./assets/owl.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> Notice how we have NOT said anything about *multiple* evaluations of a language model's output distribution (and probability space) over *words* to generate a complete sentence (in the probablity space of sentences). We will see how they relate soon.  <br style="clear: both;">
<div class="definition" data-title="Definition: Event Space">

An **event space** is the set of all possible subsets of the sample space denoted by $\mathcal{F}$ ($\LaTeX$ code: `\mathcal{F}`).

</div>

<div class="example" data-title="Example: Event Space">

</div>

TODO: something to say here about event spaces? cardinality of them?


<div class="definition" data-title="Definition: Probability Law" data-refine="probability-law">

A **probability law** is a function $\mathbb{P}: \mathcal{F} \to [0,1]$ that sends an event to a number between 0 and 1.

</div>

<div class="example" data-title="Example: Probability Law">

Consider flipping a coin. Then we model the experiment with sample space $\Omega:= \{\text{H}, \text{T}\}$, event space $\mathcal{F}:= \{\emptyset, \{\text{H}\}, \{\text{T}\}, \Omega \}$, and probability law

$$
\begin{aligned}
\mathbb{P}: \mathcal{F} \to [0,1] \\
\mathbb{P}(\emptyset)=1, \mathbb{P}(\text{H})=\frac{1}{2}, \mathbb{P}(\text{T})=\frac{1}{2}, \mathbb{P}(\Omega)=1
\end{aligned}
$$

</div>

> [!QUESTION]
> <img class="owl" src="./assets/owl.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> Why is the probability law $\mathbb{P}$ defined as a function on the event space $\mathcal{F}$ rather than the sample space $\mathcal{\Omega}$? Pause, think! Hint: Would something bad happen if we did such a thing? <br style="clear: both;">

<div class="definition" data-title="Definition: Probability Law Redefined" data-refine="probability-law">

A **probability law** is a function $\mathbb{P}: \mathcal{F} \to [0,1]$ that sends an event to a number between 0 and 1, satisfying three axioms:
<ol type="I">
<li><em>non-negativity</em>: $\mathbb{P({E})} \geq 0$</li>
<li><em>normalization</em>: $\mathbb{P(\Omega)}=1$</li>
<li><em>additivity</em>: $A \cap B = \emptyset \implies \mathbb{P}(A\cup B) = \mathbb{P}(A)+\mathbb{P}(B)$</li>
</ol>

</div>

<div style="display: flex; justify-content: space-between; align-items: center; gap: 1em; flex-wrap: wrap;">
<img class="venn_disjoint" src="./assets/venn_disjoint.webp" alt="" style="max-width: 45%; height: auto;">
<img class="venn" src="./assets/venn.webp" alt="" style="max-width: 45%; height: auto;">
</div>

$$
\begin{aligned}
\mathbb{P}(\{\text{banana}, \text{bongo}\}) &= \mathbb{P}(\{\text{banana}\} \cup \{\text{bongo}\}) \\
                                            &= \mathbb{P}(\{\text{banana}\}) + \mathbb{P}(\{\text{bongo}\})
                                            && \text{[by additivity]}\\
&= 0.1 + 0.2 \\
&= 0.3
\end{aligned}
$$

However the event $C$ which contains all foobarbaz is composed of overlapping events
(corresponding to the right figure above), so the axiom of addivitiy does not apply.
We can evaluate the union of non-disjoint (overlapping) events with the following corollary,
known as the <span class="defnote">**sum rule**</span>**sum rule**:

$$
\mathbb{P}(A\cup B) = \mathbb{P}(A)+\mathbb{P}(B)- \mathbb{P}(A \cap B)
$$

We have now sharpened our intuitive notion of **chance**, **belief**, and **probability** by formally defining them
**as the measure of the size of sets**. These sets have a home, and the measure has a domain,
namely the sample space $\Omega$ and the event space $\mathcal{F}$ and together with the probability law $\mathbb{P}$,
comprise the definition of a probability space $(\Omega, \mathcal{F}, \mathbb{P})$, albeit abstractly so.
Let us now connnect this mathematically abstract space to the more concrete probability distributions
we used in [Chapter 1. Sequence Learning](#1-sequence-learning).

#### I1.3.2 Random Variables and their Distributions

<small class="secnav">[$\leftarrow$ Intermezzo 1.3.1](#i131-probability-spaces) [$\uparrow$ Table of Contents](#i13-probability-spaces-and-their-distributions) [Intermezzo 1.3.3 $\rightarrow$](#i133-joint-marginal-conditional-and-bayes-rule)</small>

Probability distributions are the practical and concrete <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html)s we used throughout [Chapter 1. Sequence Learning](#1-sequence-learning)
when implementing the bigram and logistic regression language models.
So how do these connect to the abstract concept of probability spaces just defined?
The answer is with **random variables** and their **probability mass functions**,
which are functions that map outcomes to states, and from states to probabilities.


<img class="randvar" src="./assets/randvar.webp" alt="" style="display: block; margin: 0 auto;">

<small>Figure I.2</small>

(todo modify picture or include another picture to show distribution (probality assignment of variable taking on state))


Figure I.2 shows the same sample space $\Omega$ and event space $\mathcal{F}$ from [Chapter I.1 Probability Spaces](#i1-probability-spaces), but rather than evaluate probabilities with the probability law $\mathbb{P}: \mathcal{F} \to [0,1]$
by mapping events to the [0,1] number line (displayed in [Figure I.1]()), we create one level of **indirection** with
- a random variable $X: \Omega \to \reals$ mapping outcomes in the sample space to states on the real number line and *then* defining
- a probability mass function $p_X(x): \reals \to [0,1]$ mapping states to their probabilities.

So, starting with a sample space, we have to map outcomes to their state space with a random variable
*before* we can evaluate their probabilities with a probability mass function, rather than evaluate them directly with a probability law.
In other words, **the two types are not equivalent $p_X(x):\reals \to [0,1] \neq \mathbb{P}: \mathcal{F} \to [0,1]$**.
For example, recall from [§1.1 From Deterministic to Stochastic Logic](#11-from-deterministic-to-stochastic-logic)
<span class="smallcaps">GPT-2</span>'s <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) output `probs` when passed the input string `"Hello world, nice to"`:

```python
import numpy as np

# GPT-2's output distribution when passed input "Hello world, nice to"
# Showing top 10 most likely words out of 50257.
tokens = [" see", " meet", " hear", " have", " be", " know", " you", " talk", " say", " get"]
probs = np.array([0.3169, 0.1268, 0.1246, 0.1046, 0.0471, 0.0352, 0.0320, 0.0128, 0.0114, 0.0067])
for i in np.argsort(-probs):
    print(f"{tokens[i]} : {probs[i]:.4f}")
```
 
Here, there is a random variable $X: \Omega \to \reals$
which maps outcomes from the *abstract* sample space
$\Omega:= \{\text{see}, \text{meet}, \text{hear}, \text{have}, \text{be}, \text{know}, \text{you}, \text{talk}, \text{say}, \text{get} \}$
to  *concrete* states $x$ in state space $\reals$. That is,

$$
\begin{aligned}
&X: \Omega \to \reals \\
&X(\text{see})\mapsto 0, X(\text{meet})\mapsto1, X(\text{hear})\mapsto2, X(\text{have})\mapsto3, X(\text{be})\mapsto4, X(\text{know})\mapsto5\\
&X(\text{you})\mapsto6, X(\text{talk})\mapsto7, X(\text{say})\mapsto8, X(\text{get})\mapsto9
\end{aligned}
$$


But notice the level of indirection with the random variable. All we've done is translate from sample space to state space.
To obtain actual probabilities, we need to map from the state space $\reals$ to probabilities $[0,1]$ with the probability mass function $p_X(x): \reals \to [0,1]$.
That is,

$$
\begin{aligned}
&p_X: \reals \to [0,1] \\
&p(0)\mapsto 0.3169, p(1)\mapsto 0.1268, p(2)\mapsto 0.1246, p(3)\mapsto 0.1046, p(4)\mapsto 0.0471, p(5)\mapsto 0.0352\\
&p(6)\mapsto 0.0320, p(7)\mapsto 0.0128, p(8)\mapsto 0.0114, p(9)\mapsto 0.0067\\
\end{aligned}
$$

In other words, starting from sample space $\Omega$ we compose $X: \Omega \to \reals$ with $p_X(x): \reals \to [0,1]$
to obtain $p_X \circ X: \Omega \to [0,1]$ such that evaluating $p(X(\omega))$ results in the probability of outcome $\omega$.
(todo. this is wrong?)

But how is the multidimensional array `probs` with support in $\reals^{|V|}$ related to the abstract concept of a probability space?
We may have noticed that the definition of $p_X$ looks quite similar to that of the `probs`:

<div class="dual">

$$
\begin{aligned}
&p_X: \reals \to [0,1] \\
&p(0)\mapsto 0.3169, p(1)\mapsto 0.1268, p(2)\mapsto 0.1246, p(3)\mapsto 0.1046, p(4)\mapsto 0.0471, p(5)\mapsto 0.0352\\
&p(6)\mapsto 0.0320, p(7)\mapsto 0.0128, p(8)\mapsto 0.0114, p(9)\mapsto 0.0067\\
\end{aligned}
$$

```python
import numpy as np
probs = np.array([0.3169, 0.1268, 0.1246, 0.1046, 0.0471, 0.0352, 0.0320, 0.0128, 0.0114, 0.0067])
```

</div>

This is because an alternative conceptualization of $\reals^{10}$ is some function
$f: \{0,1,2,3,4,5,6,7,8,9\} \to \reals$<span class="sidenote-number"></span><span class="sidenote">*For conveniece sake we do store the outcomes in the `tokens` array so that we can print them next to their probabilities by looping over states $x \in \reals$ with `for i in np.argsort(-probs)`, but it's important to note that $p_X(x)$ is defined on real numbered states (represented with indices), and *not* on set-valued events.*</span> that has support in $\reals^{10}$, or more accurately, $\{0,1\}^{10}$ With these two views, an alternative conceptualization of $\reals^{10}$ is some function $f: \{0,1,2,3,4,5,6,7,8,9\} \to \reals$

- todo: rvs map from one measurable space to another. we happen to like $\reals$

On a single evaluation language models produce such probability mass functions
defined on a state space which are mapped over from an abstract sample space via random variable.
In practice, we forget about the concepts of sample spaces and random variables,
simply slugging around probability mass functions with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html)s that have support in
n-dimensional Euclidean space, where n is the size of sample space.
In other words, we keep two as conceptual mathematical definitions without implementing them with code.

At this point, we may be wondering what is the point of the random variable's indirection?
...
Now that we understand the notion of random variables and probability mass functions intuitively,
let's formally define them as concepts:


<!-- In summary, on a single evaluation language models of type $f: \Sigma^* \to \Delta^{|\Sigma|}$
produce concrete probability distributions $p_X(x): \reals \to [0,1]$ represented with `np.ndarray[index]: float`
which are mapped from sample spaces $\Omega$ via random variable $X: \Omega \to \reals$. -->

<div class="definition" data-title="Definition: Random Variable">

</div>

<div class="definition" data-title="Definition: Probability Mass Function">

</div>

<div class="definition" data-title="Definition: Probability Density Function">

</div>

<!-- somehow motivate global view

<div class="definition" data-title="Definition: Energy Function">

</div>

<div class="definition" data-title="Definition: Globally Normalized Energy Function">

</div>

<div class="definition" data-title="Definition: Locally Normalized Energy Function">

</div>

**language models**<span class="defnote" data-refine="">**language models**</span>

<div style="display: flex; justify-content: space-between; align-items: center; gap: 1em; flex-wrap: wrap;">

<img class="chain" src="./assets/chain.webp" alt="" style="max-width: 45%; height: auto;">
<img class="conditional" src="./assets/conditional.webp" alt="" style="max-width: 45%; height: auto;">

</div>

The intuition is very simple: every language model can be locally normalized.
The precise formulation however, is not.
proof with prefix probabilities

<div class="theorem" data-title="Theorem: Any distribution over sentences can be locally normalized.">

proof

</div>

however the converse direction is not a trivial result to establish
examples
- 2 state model (markov chain), non-tight
- 2 state model (markov chain), tight (absorbs)

<img class="randproc" src="./assets/randproc.webp" alt="" style="display: block; margin: 0 auto;"> -->

#### I1.3.3 Joint, Marginal, Conditional, and Bayes Rule

<small class="secnav">[$\leftarrow$ Intermezzo 1.3.2](#i132-random-variables-and-their-distributions) [$\uparrow$ Table of Contents](#i13-probability-spaces-and-their-distributions) <span></span></small>

<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

<div class="order-unit" data-chapter="2" data-track="systems"></div>

## 2. The Parallelized Multidimensional Array

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#table-of-contents) <span></span></small>

<!-- > In which we numerically implement and accelerate multidimensional arrays with the <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`]() with the `Rust` programming language and `RISC-V` instruction set architecture; implement linear solvers with linear algebra and differential calculus with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.linalg`](); accelerate such solvers with matrix decompositions. -->

<div class="epigraph">

Nothing brings fear to my heart more than a floating point number.

<span class="epigraph-source">Gerald Sussman</span>

</div>

<div class="epigraph">

If you were plowing a field, which would you rather use? Two strong oxen or 1,024 chickens?

<span class="epigraph-source">Seymour Cray</span>

</div>

<div class="epigraph">

Flops are cheap, bandwidth is money, latency is expensive.

<span class="epigraph-source">Kathy Yelick</span>

</div>

<div class="epigraph">

I was appalled to find that the mathematical notation on which I had been raised failed to fill the needs of the courses I was assigned, and I began work on extensions to notation that might serve. In particular, I adopted the matrix algebra used in my thesis work, the systematic use of matrices and higher-dimensional arrays (almost) learned in a course in Tensor Analysis rashly taken in my third year at Queen's, and (eventually) the notion of Operators in the sense introduced by Heaviside in his treatment of Maxwell's equations

<span class="epigraph-source">Ken Iverson</span>

</div>

<div class="toc">

- [2. The Parallelized Multidimensional Array](#2-the-parallelized-multidimensional-array)
  - [2.1 From Logical Shapes to Physical Storages](#21-from-logical-shapes-to-physical-storages)
    - [2.1.1 Naming Tensors](#211-naming-tensors)
    - [2.1.2 Constructing Tensors](#212-constructing-tensors)
    - [2.1.3 Reading Tensors](#213-reading-tensors)
    - [2.1.4 Updating Tensors](#214-updating-tensors)
    - [2.1.5 Testing Tensors](#215-testing-tensors)
  - [2.2 Accelerating Matrix Multiplication on Multi Core Processors](#22-accelerating-matrix-multiplication-on-multi-core-processors)
    - [2.2.1 From Stateless Substitution to Stateful Environments](#221-from-stateless-substitution-to-stateful-environments)
    - [2.2.2 From Analytically Analyzing Growth to Empirically Measuring Time](#222-from-analytically-analyzing-growth-to-empirically-measuring-time)
    - [2.2.3 From Virtual Machines to Physical Machines](#223-from-virtual-machines-to-physical-machines)
    - [2.2.4 From Managed Python to Native C (CPython API)](#224-from-managed-python-to-native-c-cpython-api)
    - [2.2.5 From Native C to Native Rust (Rust FFI)](#225-from-native-c-to-native-rust-rust-ffi)
    - [2.2.6 From Python to Rust](#226-from-python-to-rust)
    - [2.2.7 From Virtual RAM to Physical Machine Memory Hierarchies](#227-from-virtual-ram-to-physical-machine-memory-hierarchies)
  - [2.3 From Multiplying to Decomposing Matrices](#23-from-multiplying-to-decomposing-matrices)

</div>

<div class="dropcap">

After [Chapter 1. Self-Supervised Sequence Learning with Single Layer Networks](#1-self-supervised-sequence-learning-with-single-layer-networks)
and [Intermezzo One. The Language of Dimension and Stochasticity](#intermezzo-one-the-language-of-dimension-and-stochasticity),
we now understand how large language models model next-token prediction
with the dimensionality of linear algebra and the stochasticity of probability theory.

</div>

First, when we say a large language model is a function that maps
the space of input sentences to output tokens, we now understand precisely what we mean.
That is,

$$
f: V \to V^{*}
$$

is (todo), and where parameterizing next-token prediction with a discriminative perceptron
linearly separates the space of one-hot vectors by useing a weighted sum which is the standard inner product of an inner product space — that is a vector space over a field equipped with an inner product:

<div class="dual">

$$
\begin{aligned}
f: V &\to V^{*} \\
x &\mapsto
\end{aligned}
$$

```python
import borscht
import borscht.nn

class Perceptron(nn.Module):
    def __init__(self):
      self.w = borscht.Tensor(n)
      raise NotImplementedError("")

    def __call__(self, x):
      return self.w@x

model = Perceptron()
```

</div>

To score and optimize such a parameterization, we assumed that the output's are distributed according to Gaussian noise,
in which we then derive the mean squared error loss.
Such loss is then optimized by batching the $|V|$ inner products

which is a linear system equations or when grouped toghther,
a matrix-vector multiplication whose output entries are the inner products which linearly separate space when viewed from the row-oriented perspective.
Of course, we can also view the matrix-vector multiplication from the column-oriented perspective,
where the multiplication is a linear combination of the batched input matrice's column vectors
— that is a linear transformation of the batched input.

<div class="dual">

$$
\begin{aligned}
\mathscr{L}: \R^{|\Theta|} &\to \R \\
             \mathbf{w} &\mapsto

\end{aligned}
$$

```python
loss = "foo"
W = borscht.linalg.solve(X)
```

</div>



Moreover, because the statistical learning approach endows models with uncertainty about our potentially stochastic world,
next-token prediction is modeled as a conditional distribution of a random variable from some measurable probability space
over the vocabulary. That is,

$$
p_{Y|X^{1}, \dots, X^{t}}(y\mid x^{(1)}, \dots, x^{(t)})
$$

where parameterizing this probabilistic next-token prediction composes the existing weighted sum with a squashing function

<div class="dual">

$$
\begin{aligned}
f: V &\to V^{*} \\
x &\mapsto
\end{aligned}
$$

```python
import borscht
import borscht.nn

class Perceptron(nn.Module):
    def __init__(self):
      self.w = borscht.Tensor((n,m))
      raise NotImplementedError("")

    def __call__(self, x: borscht.Tensor):
      return self.w@x

class Tanh(nn.Module)
  def __init__(self):
    raise NotImplementedError("")

  def __call__(self):
    raise NotImplementedError("")

model = Perceptron()
```

</div>

And subsequently, to score and optimize such parameterization we assumed that the outputs were distributed as a Bernouilli rather than Gaussian,
in which we then derived the cross-entropy loss.

<div class="dual">

$$
\begin{aligned}
\mathscr{L}: \R^{|\Theta|} &\to \R \\
             \mathbf{w} &\mapsto

\end{aligned}
$$

```python
loss = "foo"
W = borscht.linalg.solve(X)
```

</div>

The fact that we now understand all of this the same way we understand that $2+2=4$
means that we have successfully completed our first transition from software 1.0 to software 2.0.
Specifically, from the deterministic and finitely discrete elements of software 1.0 to the stochastic and infinitely continuous elements of software 2.0.

However, we might have already noticed from [Chapter 1](#1-self-supervised-sequence-learning-with-single-layer-networks),
or especially [Intermezzo One](#intermezzo-one-the-language-of-dimension-and-stochasticity),
that when computing with a software 2.0 array programming language like <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;
">`borscht`, we use these precise mathematical concepts and properties even though we mean their computer representations and routines.
That is, the "linear algebra" in a numerical linear algebra library (which forms the basis of a deep learning framework),
is in fact **aspirational**.

That is, when we use the conecpt of vectors and matrices, what we really mean are simply rank 1 and rank 2 arrays.
We ignore that a vector is a coordinate of some vector space's basis over some field,
and that a matrix is a linear transformation from one vector space to another.

But that depends on the underlying field's associativity!
This goes away with IEEE-754 floating point arithmetic!

So in this chapter, we stop *using* <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` and start *implementing* it.
<img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` is a teaching deep learning framework — a hackable subset of `torch` —
which continues the hacker's spirit that lives in teaching systems written from scratch,
such as MIT's teaching operating system [xv6](https://mit-pdos.github.io/xv6-riscv-book/),
Cornell's educational compiler IR [bril](https://capra.cs.cornell.edu/bril/),
and Berkeley's educational core [sodor](https://github.com/ucb-bar/riscv-sodor).
Its source is heavily commented following Knuth's **literate programming**<span class="defnote">**literate programming**</span> philosophy<span class="sidenote-number"></span><span class="sidenote">*See [http://www.literateprogramming.com/](http://www.literateprogramming.com/). Given how comment-heavy the source is, choose your editor's theme so that comments are not dimmed. For VSCode, the default light theme "Light+" and the dark theme ["CommentsAreImportant"](https://marketplace.visualstudio.com/items?itemName=pluveto.comments-are-important) both work well.*</span>:
"let us change our traditional attitude to the construction of programs:
instead of imagining that our main task is to instruct a computer what to do,
let us concentrate rather on explaining to human beings what we want a computer to do."
This chapter is the prose of that explanation, and the [source](https://github.com/j4orz/borscht) itself is the condensed "just show me the code" version.
You are highly encouraged to read the two side by side, and to modify, extend, and hack on <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`.
Once you feel comfortable, graduate onto industry-level deep learning systems such as `torch` and `vllm`. See you at work.

With the first file of the source, `__init__.py`, we will understand two ideas:
how Python's module and packaging system works, since up ahead we will be implementing <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` with a mixed source of Python, Rust, CUDA Rust, and CuTeDSL (Python again!);
and how <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`'s internals are organized from a 50,000 ft view.

**Code organization.** Roughly speaking, a programming language's **module system**<span class="defnote">**module system**</span> is a collection of features to manage code organization,
whereas a **packaging system**<span class="defnote">**packaging system**</span> is a collection of features to manage code distribution.
We say roughly speaking because people call these collections by different names, but there will always be these two collections of features.
With CPython, we can of course evaluate expressions and enter statements.
But upon exiting the interpreter, none of our program persists.
This is problematic for programmers who want to share and distribute code — and we are writing a deep learning framework, so this is something we'd like to do.
The first solution is to create a file with a `.py` suffix containing such expressions and statements.
The way to interpret the file is with `python file.py`, and colloquially, this file is known as a *script*, or *module*.
If we put all of our deep learning framework in a *single* file and *only* depended on Python's standard library, we could actually distribute that single file.
However, this doesn't scale when projects naturally consist of multiple files, so a *package* is a collection of modules, initialized by its `__init__.py`.
We will talk about projects and distributions in [§2.2.4](#224-from-managed-python-to-native-c-cpython-api).

From 50,000 ft, the internals of <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` are simply the following submodules,
organized around the primary abstraction of all deep learning frameworks: the <span class="mod">Tensor</span>.
After we define the <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor`, we can abstract its semantics "upwards" by adding neural network primitives, optimizers, and linear algebra routines,
and deepen its semantics "downwards" by accelerating the evaluation of its operations — referred to as the "forward pass" —
and adding automatic differentiation — referred to as the "backward pass".

```text
borscht
├── nn        ┐
├── optim     ├── abstract the Tensor's semantics "upwards"
├── linalg    ┘
├── Tensor    <-- the primary abstraction (this chapter)
├── compile   ┐
├── ops       │
├── kernels   ├── deepen the Tensor's semantics "downwards"
├── func      │
└── engine    ┘
```

The <span class="mod">Tensor</span> itself comes in levels.
<span class="smallcaps">SITP</span> and <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` are inspired by <span class="smallcaps">SICP</span>'s dual, [<span class="smallcaps">HtDP</span>](https://cs.brown.edu/people/sk/Publications/Papers/Published/fffk-htdp-vs-sicp-journal/paper.pdf),
which has various [teaching language levels](https://docs.racket-lang.org/drracket/htdp-langs.html) with DrRacket's (originally PLT Scheme) `#lang` feature.
Likewise, the `SHELANG` environment variable selects which implementation of the <span class="mod">Tensor</span> sits behind `import borscht`:

```python
import os
_SHELANG = os.environ.get("SHELANG") or "BSL"

if   _SHELANG == "BSL":  from .tensor_managed   import Tensor1, full, mm # beginning student language implements the Tensor concept with matrix multiplication
elif _SHELANG == "ISL":  from .tensor_nativecpu import Tensor1, full, mm # intermediate student language accelerates the Tensor with the Rust programming language
# elif _SHELANG == "ISL+": from .tensor_nativegpu import Tensor1, full, mm # intermediate student language plus accelerates the Tensor with the CUDA Rust programming language
# elif _SHELANG == "ASL":  from .tensor           import Tensor, full, mm  # advanced student language abstracts device acceleration with Dispatcher, Storage, and Allocator concepts
else: raise ValueError(f"SHELANG must be one of 'BSL', 'ISL', 'ISL+', 'ASL' but got {_SHELANG!r}")
```

where `BSL` and `ISL` correspond to [§2.1](#21-from-logical-shapes-to-physical-storages) and [§2.2](#22-accelerating-matrix-multiplication-on-multi-core-processors) respectively, and `ISL+` to [§4.3](#43-from-multi-core-to-many-core-processors) (todo: wire up `ISL+` and `ASL`).

---

### 2.1 From Logical Shapes to Physical Storages
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#table-of-contents) [§2.2 $\rightarrow$](#22-accelerating-matrix-multiplication-on-multi-core-processors)</small>

> <img class="borscht_mascot" src="./assets/borscht_mascot.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> In which we implement the <span class="mod">Tensor</span> data structure from scratch in `tensor_managed.py`, the beginning student language (`BSL`) of <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`; dispel the namespace collision of the name "tensor"; virtualize logical shapes of arbitrary rank onto a single flat physical storage with strides; and construct, read, update, and test tensors with the running example of a matrix multiplication. <br style="clear: both;">

<div class="toc">

- [2.1 From Logical Shapes to Physical Storages](#21-from-logical-shapes-to-physical-storages)
  - [2.1.1 Naming Tensors](#211-naming-tensors)
  - [2.1.2 Constructing Tensors](#212-constructing-tensors)
  - [2.1.3 Reading Tensors](#213-reading-tensors)
  - [2.1.4 Updating Tensors](#214-updating-tensors)
  - [2.1.5 Testing Tensors](#215-testing-tensors)

</div>

So, given that the primary abstraction of deep learning frameworks is an array (albeit an $n$-rank one),
there is a lot of transfer from our traditional training in designing data structures for software 1.0.
Every data structure needs a way of creating, reading, updating, and deleting elements — it's <span class="smallcaps">CRUD</span> all the way down!

Although we will eventually build high-level deep learning abstractions such as <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn` and <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.optim`,
we start our deep learning system adventure by getting a single matrix multiplication to run on the CPU.
This roughly follows what is known as the incremental, or [Ghuloum approach](http://scheme2006.cs.uchicago.edu/11-ghuloum.pdf) to compiler construction,
where we implement a vertical slice of the entire compiler pipeline for a single language feature, i.e. arithmetic.
While we will literally be applying such form later with a <span class="mod">Tensor</span> compiler following PyTorch 2,
we start with a <span class="mod">Tensor</span> interpreter following PyTorch 1.
However, the one thing to realize, as we now understand from [Chapter 1](#1-self-supervised-sequence-learning-with-single-layer-networks),
is that the comparison of software 2.0's matrix multiplication to software 1.0's arithmetic could *not* be more different,
for matrix multiplication is *the* core operation of all deep learning.
There is nothing more universal than a linear operation
— "mathematics is the art of reducing any problem to linear algebra" (William Stein, of SageMath!).

Down the rabbit hole we go!

#### 2.1.1 Naming Tensors
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#21-from-logical-shapes-to-physical-storages) [§2.1.2 $\rightarrow$](#212-constructing-tensors)</small>

<div class="epigraph">

What's in a name? That which we call a rose<br>
By any other name would smell as sweet.

<span class="epigraph-source">Juliet, *Romeo and Juliet*, Act II Scene II</span>

</div>

Let us re-page [Chapter 1](#1-self-supervised-sequence-learning-with-single-layer-networks) and [Intermezzo One](#intermezzo-one-the-language-of-dimension-and-stochasticity) into our main memory.
In Chapter 1, we rediscovered the early period of artificial intelligence research where the discipline
was uncertain between the methods of connectionism and logical symbolism. We now understand the elements of the former:

- a language model is next-token prediction,
- a bigram model is a stochastic matrix,
- a discriminative perceptron model is a weighted sum that linearly separates space,
- assuming a Bernoulli results in the cross-entropy loss,
- batching weighted sums results in a linear system of equations that we can directly solve, and
- a probabilistically discriminative perceptron squashes the weighted sum into a probability.

And in Intermezzo One, we deepened our relationship with the *dimensionality* provided by linear transformations of *vector spaces*
and the *stochasticity* provided by probability distributions of *probability spaces* that was used to train our bigram and perceptron models.

Now, before we iteratively implement the <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor`, two qualifications about names are in order.

**First**, in the realm of numerical linear algebra (which forms the basis of all deep learning frameworks)
we say mathematical words like "...a vector is an element of a vector space over the field of real numbers,
which in turn has a basis that is encoded by matrices..." even though what we really mean are their computational representations.
This is known as the *Householder* convention (todo).
For instance, computer arithmetic is done with what is known as a **floating point**<span class="defnote">**floating point**</span> representation (todo: square with dtypes),
which, besides not being able to represent every real number (actual infinity is very different from potential infinity),
is not even associative!

```python
>>> type(0.2)
<class 'float'>
>>> (0.1 + 0.2) + 0.3
0.6000000000000001
>>> 0.1 + (0.2 + 0.3)
0.6
```

And, as we now understand from Intermezzo One, if we don't have associativity then we sure as don't have distributivity:

```python
>>> 0.9 * (0.2 + 0.3)
0.45
>>> 0.9 * 0.2 + 0.9 * 0.3
0.45000000000000007
```

Since a matrix over a field uses that field's definition of vector addition and scalar multiplication,
the matrices we use for computation are no longer linear either.

**Second**, the naming of <span class="mod">Tensor</span> instead of <span class="mod">NDArray</span> is unfortunate,
in the same way the naming of `Vec` instead of `Array` in Rust is.
In software 1.0, many languages use the name "vector" when what they really mean is a list
— that is, the semantics of the data structure is "list-able" or "list-like", i.e. the concept of an iterator.
Rust (the language we will be using in addition to Python) carries such historical naming,
which it inherited from C++'s <span class="smallcaps">STL</span> (Stepanov), which in turn inherited it from Scheme (Steele and Sussman).
Although this naming collision is something we got used to, it is *extremely* confusing for learners,
who are left wondering whether the semantics is literally like a vector from linear algebra, or something else.
This phenomenon, known as the "expert blindspot", is a well-known problem in the cognitive science literature<span class="sidenote-number"></span><span class="sidenote">*See [(Nathan et al., 2001)](https://pact.cs.cmu.edu/koedinger/pubs/2001_NathanEtAl_ICCS_EBS.pdf). Even Stepanov himself considered it a mistake to name the <span class="smallcaps">STL</span>'s list a vector instead of an array.*</span>.

Similarly, the naming of <span class="mod">Tensor</span> in LuaTorch, TensorFlow, and PyTorch is historical,
dating back to Yann LeCun and Léon Bottou's [neural network simulator for AmigaOS](https://x.com/norpadon/status/2045515535643758596).
While the name sounds l33t (yeah! Einstein summation), it too is *extremely* confusing for learners.
Moving forwards, in the same way that a "matrix" does *not* refer to a linear mapping,
a "tensor" does *not* refer to a bilinear mapping (todo).
Rather, the semantics of the <span class="mod">Tensor</span> data structure is "ndlist-able" or "ndlist-like".
Just understanding this namespace collision already dispels a lot of misconceptions around deep learning systems.
In the same way that auto-regressive large language models are "just" next-token prediction,
deep learning frameworks are "just" $n$-rank arrays.

With those qualifications aside, let us consider the previously mentioned matrix multiplication
— pirozhki (пирожки) go well with borscht (борщ)!
Our task for the remainder of `tensor_managed.py` is to let the user construct, read, and multiply
two matrices $A$ and $B$ with shapes `(2,3)` and `(3,2)` respectively.
Note that we will interchangeably describe a tensor as "a matrix of shape `(2,3)`" and "a 2x3 matrix"; both have the same meaning of **shape**<span class="defnote">**shape**</span>.

```python
>>> import borscht
>>> A = borscht.full((2,3), 3.141592)               # 1. constructing tensors + ...
>>> B = borscht.full((3,2), 3.141592)

>>> A                                               # 2. reading tensors + ...
tensor([[3.1416, 3.1416, 3.1416],
        [3.1416, 3.1416, 3.1416]])
>>> B
tensor([[3.1416, 3.1416],
        [3.1416, 3.1416],
        [3.1416, 3.1416]])

>>> borscht.mm(A,B)                                 # 3. updating tensors + ...
tensor([[29.6088, 29.6088],
        [29.6088, 29.6088]])
```

For an interactive experience, `cd` into <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`'s Python source,
ensure that types check and tests pass, and enter the expressions above into the interpreter:

```sh
$ cd borscht/python/borscht   # cd into borscht's python source
$ uv run pyrefly check        # ensure types check
$ uv run pytest               # ensure tests pass
$ uv run python               # run the interpreter, and enter the expressions above
```

or persist them as a program and run the file as a script with `uv run tensor_managed.py`<span class="sidenote-number"></span><span class="sidenote">*Install the pyrefly extension for your editor to see the inlay type hints that `A`, `B`, and `C` all have type `Tensor1`. For VSCode, configure `"python.analysis.inlayHints.variableTypes": true`, `"python.analysis.inlayHints.functionReturnTypes": true`, and `"python.analysis.inlayHints.callArgumentNames": "all"` in your user settings.*</span>:

```python
def _main():
    import borscht
    A = borscht.full((2,3), 3.141592) # some pie ...
    B = borscht.full((3,2), 3.141592)
    C = borscht.mm(A,B) # .. and some borscht!
    print(C)
```

#### 2.1.2 Constructing Tensors
<small class="secnav">[$\leftarrow$ §2.1.1](#211-naming-tensors) [$\uparrow$ Table of Contents](#21-from-logical-shapes-to-physical-storages) [§2.1.3 $\rightarrow$](#213-reading-tensors)</small>

Although Python does indeed have `@staticmethod` and `@classmethod` decorators,
<img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`'s constructors (factory methods) are free functions,
following `torch` and `numpy`, which in turn were inspired by MATLAB and APL.
Many design decisions of systems with history are implicitly inherited rather than explicitly designed.
For now, <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.full(size, fill_value)` is simply a wrapper around `Tensor1.__init__()`:

```python
def full(size: tuple[int, ...], fill_value: float) -> Tensor1:
    """Create a Tensor1 of shape `size` filled with `fill_value`.

    Examples:
        >>> A = full((2, 3), 3.141592)
        >>> A
        tensor([[3.1416, 3.1416, 3.1416],
                [3.1416, 3.1416, 3.1416]])
        >>> A.shape
        (2, 3)
    """
    return Tensor1(size, fill_value)
```

A tensor is nothing more than a multidimensional (that is, multi-rank) array that approximates some element of $\R^{d_0 \times \cdots \times d_n}$,
and so the first field of `Tensor1` is a `shape` tuple which stores $(d_0, \dots, d_n)$:

```python
class Tensor1: # the more accurate name for the Tensor data structure is an NDArray, like numpy and jax
    def __init__(self, shape: tuple[int, ...], fill_value: float):
        self.shape: tuple[int, ...] = shape
```

However, because our machines don't have buffers of arbitrary rank, we have to **virtualize**<span class="defnote">**virtualize**</span> physical storage into a logical shape.
This is no different than when an operating system virtualizes physical storage into logical directories, or physical memory into, well... virtual memory.
How do we do this?
Let's first consider an $n \times m$ matrix.
To be concrete, the $2 \times 3$ matrix $A$, whose elements (while all `3.141592`) are denoted by $a_{ij}$:

```text
                 m columns
               <----------->
         ^   [ a11  a12  a13 ]
 n rows  v   [ a21  a22  a23 ]
```

**The naive solution.** We *could* literally design the `Tensor1` data structure with $n$ nested arrays.
One could even argue that if a single machine ran out of memory and storage, we could offload onto distributed machines.
The primary reason why this is not a desirable design is that we have to *allocate* an array per additional rank.
In systems programming, allocation is something that should be avoided if possible,
the same way that in "non"-systems programming, a non-polynomial algorithm should be avoided.
This is because moving data from memory to processor is extremely expensive, as we'll understand more later.
Can we be more clever?

**Being more clever, for an $n \times m$ matrix.** To derive a second solution, let's use *wishful thinking*, a powerful strategy for synthesis.
What *if* we had a single allocation of a flat array for the $n \times m$ matrix?
Clearly, it would have to have $n \cdot m$ elements. For the $2 \times 3$ matrix above, the flat array would have 6 elements total.
Let's do the stupidly obvious thing, which is to store all elements row by row in this single array, i.e. "flattening" the matrix:

```text
                 m columns
               <----------->
         ^   [ a11  a12  a13 ]                       [a11, a12, a13, a21, a22, a23] <- Nice! A *single allocation*
 n rows  v   [ a21  a22  a23 ]

              Logical concept                               Physical reality
```

But what if we wanted to access $a_{23}$ by indexing `A[(1,2)]`?
How do we traverse the flat array? How do we map the logical index `(1,2)` to the physical index `5`?
Pause and think!

The key observation to make is that we want to *skip* the first 3 elements in the physical storage,
which is equivalent to skipping the first row in the logical picture.
We can skip the first three elements by multiplying the logical index `1` by `3`.
This makes us jump from index `0` to index `0+(1*3)=3`.
Then, once we've skipped the first three elements, we can *use* the logical index `2` by adding it to the current index of `3`.
This gives us `3+2=5`.
**This works more generally for any $n \times m$ matrix, where instead of 3 we multiply by the number of columns $m$.**

**Does it generalize for a $p \times n \times m$ tensor?** Although more unwieldy, how does this work for indexing a rank-3 array with shape `(p,n,m)` with index `(i,j,k)`?
Consider a concrete logical shape of `(4,2,3)`:

```text
                         +-----+-----+-----+
                        /     /     /     /|
                       /     /     /     / |
                      +-----+-----+-----+  +
                     /     /     /     /| /|
                    /     /     /     / |/ |
                   +-----+-----+-----+  +  +
                  /     /     /     /| /| /
                 /     /     /     / |/ |/   /
                +-----+-----+-----+  +  +   /
               /     /     /     /| /| /   /
              /     /     /     / |/ |/   /
             +-----+-----+-----+  +  +   /
         ^   |     |     |     | /| /   /  4 deep
         |   |     |     |     |/ |/   /
 2 rows  |   +-----+-----+-----+  +   /
         |   |     |     |     | /   /
         v   |     |     |     |/   /
             +-----+-----+-----+   /
             <----------------->
                  3 columns
```

Then the physical array with a single allocation has to have length `4*2*3=24`.
But how would we lay out the elements in physical memory?
Since we've conveniently considered a rank-3 array where the previous matrix shape of `(2,3)` is a sub-problem,
we can simply flatten this rank-3 array by flattening each of the four matrices, one by one.
Denoting each matrix by $A$, $B$, $C$, $D$, we would have

```text
[a11, a12, a13, a21, a22, a23, b11, b12, b13, b21, b22, b23, c11, c12, c13, c21, c22, c23, d11, d12, d13, d21, d22, d23]
```

And how do we recover the logical semantics of indexing with `(i,j,k)`?
Say, returning $d_{23}$ when a user indexes with `[(3,1,2)]`?
We continue the same pattern from the previous case, except we *skip* twice over with the first two indices.

1. **First index.** The first index is `3`, which means we want to skip over the first 3 matrices.
   We can do this by multiplying the logical index `3` by the size of each matrix, which is `3*(2*3)=18`.
   This lets us jump from index `0` to index `0+18=18`.
   Notice how the second and third indices of `1` and `2`, along with the shape of the matrix $D$ being $2 \times 3$, are the same as the previous case.
   The only thing that is different is that we are starting at index `18`, which selected *which* matrix to tunnel into.
2. **Second index.** Since the second index is `1`, we want to skip over the first row of matrix $D$.
   We can do this by multiplying the logical index `1` by the size of the row vector, which is `1*3=3`.
   This lets us jump from index `18` to index `18+3=21`.
3. **Third index.** And finally, with a third index of `2`, we jump from index `21` to `21+2=23`.
   Like the previous example, we are no longer skipping anything, just *using* the last index directly.
   As a sanity check, this is in fact the last index of the physical array with length `24`.

Taking a step back, we took the first index `i` and multiplied it by the size of the remaining sub-arrays, $n \cdot m$;
we took the second index `j` and multiplied it by the size of the remaining sub-array, $m$;
and once we reached the last index `k`, we simply added it to the current index, that is, multiplied `k` by $1$.

Do we notice the pattern? Can we generalize it for an arbitrary ndarray with shape $(d_0, \dots, d_n)$?
After making the key idea of skipping and jumping indices in the physical storage,
the key observation to make is that said skipping is done by
correspondingly multiplying the index $(i,j,k)$ with another tuple, $(n \cdot m, m, 1)$, known as the **stride**<span class="defnote">**stride**</span>.
We say a stride is the tuple of numbers we multiply our indices by to skip and jump over the relevant elements.
For a shape $(d_0, \dots, d_n)$, the stride of rank $r$ is the product of all the dimensions after it,
and a logical index is mapped to a physical one with a dot product:

$$
s_r = \prod_{q=r+1}^{n} d_q, \qquad \text{offset}(i_0, \dots, i_n) = \sum_{r=0}^{n} i_r \, s_r
$$

which completes `Tensor1.__init__()` (todo: test zero-size dims).
We could optimize the stride expression by multiplying from right to left with a running product, but we'll keep it as is for now:

```python
import math

class Tensor1:
    def __init__(self, shape: tuple[int, ...], fill_value: float):
        self.shape: tuple[int, ...] = shape                                                     # the logical shape (d0,...,dn)
        self.stride: tuple[int, ...] = tuple(math.prod(self.shape[d+1:]) for d in range(len(self.shape)))
        self.storage: list[float] = [fill_value] * math.prod(self.shape)                        # a flat list, only one allocation!
        self.ndim: int = len(shape)                                                             # the rank, i.e. the number of dimensions
```

That's all a `Tensor1` is!
A tensor, computationally speaking, is a logical shape virtualized by a stride to physical storage.
A computational `Tensor1` of shape $(d_0, \dots, d_n)$ aspirationally represents the vector space $\R^{d_0 \times \cdots \times d_n}$.
As is a logical shape virtualized onto physical storage, so too is a programmer's abstraction virtualized onto the machine's reality.

#### 2.1.3 Reading Tensors
<small class="secnav">[$\leftarrow$ §2.1.2](#212-constructing-tensors) [$\uparrow$ Table of Contents](#21-from-logical-shapes-to-physical-storages) [§2.1.4 $\rightarrow$](#214-updating-tensors)</small>

Continuing with our running example, in order to test our matrix multiplication of $A$ and $B$, we need to be able to read tensors.
Before we can even print $C$, we are not even able to print $A$ nor $B$:

```python
>>> A = full((2, 3), 3.141592)
>>> A
<borscht.tensor_managed.Tensor1 object at 0x10b264ad0>
```

[`print()`](https://docs.python.org/3/library/functions.html#print) converts its arguments with `__str__()`,
which [falls back](https://docs.python.org/3/library/stdtypes.html#str) to `__repr__()`,
which in turn is inherited from `object.__repr__`, which prints the memory address of the allocated object.
Instead, what we'd like to print are the actual elements of the tensor:

- for a scalar, we just want to print the number: `tensor(3.1416)`,
- for a vector, we print the list of numbers surrounded by brackets: `tensor([3.1416, 3.1416, 3.1416])`,
- for a matrix, we print the row vectors on each line,
- for a 3-rank array, we won't be printing a 3D ascii cube. Rather, the matrix is the primary unit, and we insert one new line in between the matrices,
- for a 4-rank array, we insert two new lines in between the 3-rank arrays,

and so on, for any arbitrary $n$-rank array:

```python
>>> full((2,3), 3.141592)
tensor([[3.1416, 3.1416, 3.1416],
        [3.1416, 3.1416, 3.1416]])
>>> full((2, 2, 3), 3.141592)
tensor([[[3.1416, 3.1416, 3.1416],
         [3.1416, 3.1416, 3.1416]],

        [[3.1416, 3.1416, 3.1416],
         [3.1416, 3.1416, 3.1416]]])
```

The recursive helper `_str(r, i, s)` produces the string for `self` starting at the logical rank `r` (starting at `0`),
the physical index `i` into `self.storage`, indented with `s` spaces (starting at `len("tensor(")=7`):

```python
    def __repr__(self) -> str:
        return "tensor(" + self._str(0, 0, len("tensor(")) + ")"

    def _str(self, r: int, i: int, s: int) -> str:
        if r == self.ndim: return f"{self.storage[i]:.4f}"                        # base case: we've stepped through all logical dimensions
        elements = [self._str(r+1, i+d*self.stride[r], s+1) for d in range(self.shape[r])] # recurse for every dimension d of the current rank
        separator = ", " if r == self.ndim-1 else "," + ("\n"*(self.ndim-r-1)) + (" "*(s+1))
        return "[" + separator.join(elements) + "]"
```

The rank `r` and spaces `s` are always incremented by 1, marching across the shape and the indentation respectively,
whereas the index `i` is incremented by striding. Let us take a moment to convince ourselves that `d*self.stride[r]` is correct.
If we're generating the string for a row vector, we separate numbers with `", "`;
otherwise for an $n$-rank array with $n \geq 2$, we separate the sub-arrays with `self.ndim-r-1` new lines and `s+1` spaces
(i.e. `self.ndim=2` gives `2-0-1=1` new line for a matrix, not 2).
Tracing the evaluation for a vector and a matrix:

```text
>>> A = full((3,), 3.141592)                              # vector: shape (3,), stride (1,)
>>> A._str(r=0, i=0, s=7)
r != self.ndim so elements = [
├─ d=0 → _str(r=1, i=0+0*1=0, s=8) → r == self.ndim → self.storage[0],
├─ d=1 → _str(r=1, i=0+1*1=1, s=8) → r == self.ndim → self.storage[1],
└─ d=2 → _str(r=1, i=0+2*1=2, s=8) → r == self.ndim → self.storage[2],
]  separator = ", "

>>> A = full((2,3), 3.141592)                             # matrix: shape (2,3), stride (3,1)
>>> A._str(r=0, i=0, s=7)
r != self.ndim so elements = [
├─ d=0 → _str(r=1 aka sh: (3,) st: (1,), i=0+(0*3)=0, s=8) → "[3.1416, 3.1416, 3.1416]",
└─ d=1 → _str(r=1 aka sh: (3,) st: (1,), i=0+(1*3)=3, s=8) → "[3.1416, 3.1416, 3.1416]",
]  separator = "," + 1 newline + 8 spaces
```

#### 2.1.4 Updating Tensors
<small class="secnav">[$\leftarrow$ §2.1.3](#213-reading-tensors) [$\uparrow$ Table of Contents](#21-from-logical-shapes-to-physical-storages) [§2.1.5 $\rightarrow$](#215-testing-tensors)</small>

Continuing with our running example of multiplying $C=AB$, now that we're able to construct $A$ and $B$, and read $A$ and $B$ (and thus $C$),
we can now implement a routine to evaluate an expression of matrix multiplication.
The routine for matrix multiplication is a literal translation of the definition, and is also what we do by hand:

```text
              <------- p ------->                   <---- m ---->                   <---- m ---->
            ^ +-----+-----+-----+                 ^ +-----+-----+                 ^ +-----+-----+
          n | | a11 | a12 | a13 |               p | | b11 | b12 |               n | | c11 | c12 |
 A  =       | | a21 | a22 | a23 |      B  =       | | b21 | b22 |      C  =       | | c21 | c22 |
            v +-----+-----+-----+                 | | b31 | b32 |                 v +-----+-----+
                                                  v +-----+-----+

               A: (n,p) = (2,3)                   B: (p,m) = (3,2)                C: (n,m) = (2,2)
```

Recall that although the end result of the matmul $C=AB$ is an $n \times m$ matrix $C$,
there are in fact *two* different perspectives of *how* we evaluate such a matmul.

**1. The column-oriented perspective**, where the matrix multiplication is viewed *as* a linear combination
of $A$'s $p$ columns with each of $B$'s columns, which have a shape of `(p)`.
Since $A$'s columns have a shape of `(n)`, $C$'s output columns also have a shape of `(n)`,
and since we take a linear combination *for each* of $B$'s $m$ columns, $C$ has $m$ output columns, resulting in a shape of `(n,m)`:

```text
  .--------------------------- b11 ---------------------------.
  |                 .----------------- b21 -----------------. |
  |                 |                 .------- b31 -------. | |
  |                 |                 |                   | | |
  |    +-----+      |    +-----+      |    +-----+       +-----+-----+       ^ +-----+
  v    | a11 |      v    | a12 |      v    | a13 |       | b11 | b12 |     n | | c11 |
     * | a21 |  +      * | a22 |  +      * | a23 |       | b21 | b22 |  =    | | c21 |
       +-----+           +-----+           +-----+       | b31 | b32 |       v +-----+
                                                         +-----+-----+

  .------------------------------ b12 ------------------------------.
  |                 .-------------------- b22 --------------------. |
  |                 |                 .---------- b32 ----------. | |
  |                 |                 |                         | | |       <---- m ---->
  |    +-----+      |    +-----+      |    +-----+       +-----+-----+       ^ +-----+-----+
  v    | a11 |      v    | a12 |      v    | a13 |       | b11 | b12 |     n | | c11 | c12 |
     * | a21 |  +      * | a22 |  +      * | a23 |       | b21 | b22 |  =    | | c21 | c22 |
       +-----+           +-----+           +-----+       | b31 | b32 |       v +-----+-----+
                                                         +-----+-----+
```

This perspective is more semantically meaningful because we can view matrix multiplication as
a *composition* of the linear transformations encoded by $B$ and subsequently $A$.
For each column vector $b_i$ of $B$, take a linear combination of $A$'s column vectors weighted by $b_i$'s entries.
Then $C$ is simply the composition of linear transformations, and any subsequent matrix-vector multiplication with $C$ is the composed linear transformation.

**2. The row-oriented perspective**, where the matrix multiplication is viewed *as* an inner product (often the standard inner product, i.e. the dot product).
Each output of the inner product is a *scalar* of $C$ as opposed to a column *vector* of $C$:

```text
                                              m columns
                                       <--------------------->
                                                 +---------+
                                   ^   [  3.1416 |  3.1416 | ]
                           p rows  |   [  3.1416 |  3.1416 | ]    B: (p,m) = (3,2)
                                   v   [  3.1416 |  3.1416 | ]
                                                 +----+----+
            p columns                                 |
  <---------------------------->                      |
    +------------------------+                   +----v----+  each element cij is the dot product..
^ [ | 3.1416  3.1416  3.1416 | ] ----> [ 29.6088 | 29.6088 | ] ..of A's row vector and B's col vector
n |   +------------------------+                   +---------+
v [   3.1416  3.1416  3.1416   ]       [ 29.6088   29.6088   ]

         A: (n,p) = (2,3)                 C: (n,m) = (2,2)
```

This view lends itself more naturally to a computational transliteration,
because we evaluate the matrix multiplication per-scalar, rather than per-vector.
After checking the preconditions for a well-defined matrix multiplication, we allocate the output,
alias the inputs and output with Hungarian notation shape suffixes (see [§1.1.3](#113-the-joint-and-marginal-with-tensor-broadcasting)),
and since $A$ and $B$ are virtualized, we map the logical indices $(i,k)$ and $(k,j)$ to physical ones with strides:

```python
def mm(A: Tensor1, B: Tensor1) -> Tensor1:
    """Multiply the (n,k) matrix `A` with the (k,m) matrix `B` into a new (n,m) matrix.

    Examples:
        >>> A = full((2, 3), 3.141592)
        >>> B = full((3, 2), 3.141592)
        >>> mm(A, B)
        tensor([[29.6088, 29.6088],
                [29.6088, 29.6088]])
        >>> mm(A, A)
        Traceback (most recent call last):
        ...
        RuntimeError: A and B shapes cannot be multiplied (2x3 and 2x3)
    """
    # preconditions for well-defined matrix multiplication
    (nrows, p), (p2, mcols) = A.shape, B.shape
    if len(A.shape) != 2 or len(B.shape) != 2: raise RuntimeError("self must be a matrix" if len(A.shape) != 2 else "B must be a matrix")
    if p != p2: raise RuntimeError(f"A and B shapes cannot be multiplied ({nrows}x{p} and {p2}x{mcols})")

    # allocating output and aliasing
    C = full((nrows, mcols), 0.0)
    A_NP, B_PM, C_NM = A, B, C
    (ijmp, kjmp), (k2jmp, jjmp), (istridec, jstridec) = A.stride, B.stride, C.stride
    A_buf, B_buf, C_buf = A_NP.storage, B_PM.storage, C_NM.storage

    # and now for the transliteration..
    for i in range(nrows):                 # for each of A's n rows..
        for j in range(mcols):             # ..loop through B's m cols..
            dot_product = 0.0
            for k in range(p):             # ..take their p-dimensional dot product A[(i,k)] * B[(k,j)]..
                dot_product += A_buf[i*ijmp + k*kjmp] * B_buf[k*k2jmp + j*jjmp]
            C_buf[i*istridec + j*jstridec] = dot_product # ..and update C[(i,j)] (strided) by flushing dot_product

    return C
```

In summary, we have now defined

- the `Tensor1` data structure, aspirationally representing the vector space $\R^{d_1 \times \cdots \times d_n}$, and
- the matrix multiplication algorithm, aspirationally representing the composition of linear transformations $L_1: \R^k \to \R^n$ and $L_2: \R^m \to \R^k$.

#### 2.1.5 Testing Tensors
<small class="secnav">[$\leftarrow$ §2.1.4](#214-updating-tensors) [$\uparrow$ Table of Contents](#21-from-logical-shapes-to-physical-storages) [§2.2 $\rightarrow$](#22-accelerating-matrix-multiplication-on-multi-core-processors)</small>

Returning to our running example, the `Examples:` in the docstrings above are [doctests](https://docs.python.org/3/library/doctest.html):
expressions entered into the interpreter alongside their expected output, which double as documentation *and* tests.
Running `uv run tensor_managed.py` evaluates our running example as a script with

```python
if __name__ == "__main__": _main()
```

while `uv run pytest` runs the test suite under `python/tests`.
Moreover, <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` uses `numpy` and `torch` as **oracles**<span class="defnote">**oracle**</span>
— reference implementations whose outputs our own implementation is checked against (todo: `fuzz_mm()`, fuzzing `mm` against `torch.mm` on random shapes).

To summarize, we now have a 50,000 ft view of <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`'s internals,
and we understand the core essence of the <span class="mod">Tensor</span> concept and its primary algorithm of matrix multiplication.
It is now time to accelerate our `Tensor1` with the Rust programming language!

---

### 2.2 Accelerating Matrix Multiplication on Multi Core Processors
<small class="secnav">[$\leftarrow$ §2.1](#21-from-logical-shapes-to-physical-storages) [$\uparrow$ Table of Contents](#table-of-contents) [§2.3 $\rightarrow$](#23-from-multiplying-to-decomposing-matrices)</small>

> <img class="borscht_mascot" src="./assets/borscht_mascot.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> In which we move from the mathematician's concern of correctness to the programmer's concern of performance, refining our model of evaluation from substitution to environments; measure the speedup of a native matrix multiplication over a managed one; explain it by the difference between virtual machines and physical machines; and set up <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`'s mixed Python and Rust source with the CPython API, Rust's FFI, `pyo3` and `maturin` to transliterate matrix multiplication to Rust in `tensor_nativecpu.py`, the intermediate student language (`ISL`). <br style="clear: both;">

<div class="toc">

- [2.2 Accelerating Matrix Multiplication on Multi Core Processors](#22-accelerating-matrix-multiplication-on-multi-core-processors)
  - [2.2.1 From Stateless Substitution to Stateful Environments](#221-from-stateless-substitution-to-stateful-environments)
  - [2.2.2 From Analytically Analyzing Growth to Empirically Measuring Time](#222-from-analytically-analyzing-growth-to-empirically-measuring-time)
  - [2.2.3 From Virtual Machines to Physical Machines](#223-from-virtual-machines-to-physical-machines)
  - [2.2.4 From Managed Python to Native C (CPython API)](#224-from-managed-python-to-native-c-cpython-api)
  - [2.2.5 From Native C to Native Rust (Rust FFI)](#225-from-native-c-to-native-rust-rust-ffi)
  - [2.2.6 From Python to Rust](#226-from-python-to-rust)
  - [2.2.7 From Virtual RAM to Physical Machine Memory Hierarchies](#227-from-virtual-ram-to-physical-machine-memory-hierarchies)

</div>

In this chapter, we will be **natively**<span class="defnote">**native**</span> accelerating the matrix multiplication algorithm
— where natively means the algorithm's program is executed directly by the physical processor —
on a CPU (i.e. RISC-V) using Rust.
In fact, we will be reusing the `Tensor1` data structure and the `full` constructor from [§2.1](#21-from-logical-shapes-to-physical-storages) as-is.
The acceleration is split across three groups of files:

| | §2.2 CPU (`ISL`) |
|---|---|
| A. Python source | `tensor_nativecpu.py` |
| B. Python/Rust interop | `pyproject.toml`, `Cargo.toml` |
| C. Rust source | `lib.rs`, `kernelscpu/mod.rs` |

#### 2.2.1 From Stateless Substitution to Stateful Environments
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#22-accelerating-matrix-multiplication-on-multi-core-processors) [§2.2.2 $\rightarrow$](#222-from-analytically-analyzing-growth-to-empirically-measuring-time)</small>

If a mathematician or physicist who didn't know about the internals of computers started using <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor`s,
they could construct and read tensors, and treat them *as if* they were coordinates of some basis of $\R^{d_1 \times \cdots \times d_n}$.
To them, the `Tensor1` has only user-visible state; hidden from them is the stride and storage,
even though these are technically not private Python fields (prefixed with `_`):

| `Tensor1` | | |
|---|---|---|
| `+` | `shape` | `tuple[int, ...]` |
| `+` | `ndim` | `int` |
| `-` | `stride` | `tuple[int, ...]` |
| `-` | `storage` | `list[float]` |

where `+` denotes user-visible state and `-` denotes user-hidden state (abstracted away).
And moreover, multiplying two matrices is simply treated as evaluating the definition of matrix multiplication
(or, if we were physicists, $C_{ij} = A_{ik}B_{kj}$ — repeated $k$? sum it. "A great discovery!" — which is `einsum("ik,kj->ij", A, B)`. Look, no sigma).
Hidden from them is the mapping of logical indices to physical ones, and the procedural control flow to traverse the output matrix $C$:

<div class="dual">

$$
\begin{aligned}
\text{mm}: \R^{n \times p} \times \R^{p \times m} &\to \R^{n \times m} \\
(A, B) &\mapsto C, \quad c_{ij} = \sum_{k=1}^{p} a_{ik} b_{kj}
\end{aligned}
$$

```python
for i in range(nrows):
    for j in range(mcols):
        dot_product = 0.0
        for k in range(p):
            dot_product += A_buf[i*ijmp + k*kjmp] * B_buf[k*k2jmp + j*jjmp]
        C_buf[i*istridec + j*jstridec] = dot_product
```

</div>

While the mathematicians have to come to terms with their ideals of real numbers and real analysis not actually being so *real*,
and join the physicists, computer scientists, and numerical analysts in reality with floating point numerics,
the current `Tensor1` data structure and matrix multiplication algorithm is satisfactory.
They don't even need to worry about any striding nonsense! Striding memory is so beneath the working mathematician!

When we first learned the art of designing programs, we learned that the rules of how procedure application is evaluated were similar to those of middle school algebra.
That is, *substitution*.
This [substitution model](https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/6515/sicp.zip/full-text/book/book-Z-H-10.html#%_sec_1.1.5) of computation (<span class="smallcaps">SICP</span> 1.1.5)
is similar to the one that mathematicians and physicists have when an interpreter evaluates their program.

As programmers, we know there is stateful memory. And so once our programs started using mutation,
we refined our model of evaluation to that of the [environment model](https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/6515/sicp.zip/full-text/book/book-Z-H-21.html#%_sec_3.2) (<span class="smallcaps">SICP</span> 3.2),
where there is an environment of bindings which associates names to values — exactly the aliasing of `A_buf`, `B_buf`, and `C_buf` we did in `mm`.
The two models are similar to the two models of computation in theoretical computer science: the lambda calculus and the Turing machine.
Go take a theory of computation course!

Mathematics and computation have a close relationship, where they concern themselves with
the same objects, or the same *mathema* (μάθημα), which in Greek literally means "that which is learnt", "what one gets to know".
In the case of the `Tensor1` data structure and its matrix multiplication algorithm, mathematicians prioritize the *definitions* and the *proofs* of their properties.
They are not so much interested in their *evaluation*.
**This is where programmers differ from our mathematical cousins, because we care about the evaluation of these objects.**
That is, in addition to caring about *correctness* (did I get the right answer?)
we also care about *performance* (did I get the right answer cheaply?).
We say cheaply because performance is about the *cost* of inputs to receive an output,
where the cost can be running time, memory space, energy, or bandwidth — speed is just one way to measure cost.
In this way, a programmer in the valley is similar to the investor on Wall Street: at what price is the output *worth* it?

#### 2.2.2 From Analytically Analyzing Growth to Empirically Measuring Time
<small class="secnav">[$\leftarrow$ §2.2.1](#221-from-stateless-substitution-to-stateful-environments) [$\uparrow$ Table of Contents](#22-accelerating-matrix-multiplication-on-multi-core-processors) [§2.2.3 $\rightarrow$](#223-from-virtual-machines-to-physical-machines)</small>

Since we programmers care about performance, and in this case speed, how much time did our matrix multiplication algorithm from [§2.1.4](#214-updating-tensors) take?
One way is to measure it. But first, we need a way of modeling the cost of a program with respect to time.
In the natural sciences, in order to model a physical process, experimental data must be collected and the underlying analytical formula (if there is one) must be inferred
— in fact, that is the essence of machine learning and deep learning: they mechanize induction.
In contrast, with the artificial sciences like computer science, we have *access* to the source code of our computational processes.
Given that processes in the artificial sciences are not black boxes like the ones of the natural sciences,
we can *model* and *predict* the cost of our program.

Before we can analyze the cost of an algorithm, we need a model of the underlying machine that will execute the program.
Most algorithm analysis follows a model similar to the environment model of computation, known as the **random-access machine (RAM) model**<span class="defnote">**RAM model**</span> (todo).
Under the RAM model, the time complexity of the triple loop is $n \mapsto n^3$ (todo).
Continuing down the route of classical algorithm analysis (todo: divide and conquer, <span class="smallcaps">CLRS</span>),
we would be led to an algorithm known as Strassen's algorithm, with time complexity $n \mapsto n^{\log_2 7} \approx n^{2.81}$ (todo).

Instead of *analytically* analyzing the software algorithm's asymptotics to predict worst-case time *complexity*,
we can *empirically* use the hardware performance counters to measure actual wall-clock time,
timing the managed matrix multiplication `mm_managed` from `tensor_managed.py` as a baseline.
Moreover, the first optimization we make to the standard triple loop matrix multiplication algorithm is
to simply change the implementation language from Python to Rust with `mm_native`, so that the code gets executed *directly* by a physical processor.
That is, to follow the advice of the crowd and "rewrite it in Rust".
While the *absolute* speed will vary depending on your hardware,
what is the *relative speedup* of the Rust implementation with respect to the Python one?
Run `uv run tensor_nativecpu.py` on your machine:

```python
import time

def _main():
    n = 256
    A, B = full((n, n), 1.0), full((n, n), 1.0)

    t0 = time.perf_counter()
    mm_managed(A, B) # the managed matrix multiplication from tensor_managed.py
    t_virtual = time.perf_counter() - t0
    print(f"{n}x{n} mm_managed: {t_virtual*1e3:.1f} ms")

    t0 = time.perf_counter()
    mm_native(A, B)  # the native matrix multiplication from kernelscpu/mod.rs
    t_physical = time.perf_counter() - t0
    print(f"{n}x{n} mm_native: {t_physical*1e3:.1f} ms, speedup: {t_virtual / t_physical:.2f}x")
```

2x, 5x, 10x, 20x, 50x? What explains this?

#### 2.2.3 From Virtual Machines to Physical Machines
<small class="secnav">[$\leftarrow$ §2.2.2](#222-from-analytically-analyzing-growth-to-empirically-measuring-time) [$\uparrow$ Table of Contents](#22-accelerating-matrix-multiplication-on-multi-core-processors) [§2.2.4 $\rightarrow$](#224-from-managed-python-to-native-c-cpython-api)</small>

As already hinted by the different names of `mm_managed` and `mm_native`, besides Python and Rust offering different language *features* to programmers
(for instance, they provide different features with respect to mutation and asynchrony), they are also differentiated by their *evaluation*,
meaning, how do the expressions and statements of source programs written in a `.py` file and a `.rs` file get run?

The physical processors that are implemented with silicon and electricity only understand a more primitive machine language referred to as **instruction sets**<span class="defnote">**instruction set**</span>
— the primary ones being x86, ARM, and RISC-V — so how is this semantic gap bridged?
It can be bridged by *interpretation* or *compilation*:

- An **interpreter**<span class="defnote">**interpreter**</span> *simulates* the source program with a virtual machine implemented with software (another programming language),
  i.e. the primary Python interpreter CPython is implemented with C.
- A **compiler**<span class="defnote">**compiler**</span> *translates* the source program to a target program,
  i.e. the primary Rust compiler `rustc` translates Rust programs to x86/ARM/RISC-V programs.
  The target program is then *executed* by a physical machine implemented with hardware (silicon).

```text
  (1) Interpretation                         (2) Compilation

  source program   input                     source program                            input
         |           |                              |                                    |
         v           v                              v                                    v
     +------------------+                       +------------------+            +------------------+
     |   interpreter    |                       |     compiler     |   emits    |  target program  |
     |    (software)    | ---> output           |    (software)    | ---------> |  (machine code)  | ---> output
     +------------------+                       +------------------+            +------------------+
     |     hardware     |                       |     hardware     |            |     hardware     |
     +------------------+                       +------------------+            +------------------+
     <---- run time ---->                       <-- compile time -->            <---- run time ---->
```

In both scenarios, there is of course underlying hardware running.
The question is *which* evaluator our program is evaluated by: a *virtual machine* or a *physical machine*?
If our program is being interpreted, it's *indirectly* running on hardware, because there is a *layer* of indirection (i.e. the interpreter).
If our program is first compiled, then executed, it's *directly* running on hardware.
This is *why* `mm_native` has a speedup of 2x, 5x, 10x, 20x, depending on the underlying machine: it runs directly on the hardware<span class="sidenote-number"></span><span class="sidenote">*Interpretation vs. compilation and virtual vs. physical machine is a false dichotomy and actually a spectrum, for there is JIT compilation, which starts off by interpreting code and then switches to compilation for performance-sensitive spots. This is what the Java Virtual Machine (JVM) does.*</span>.

We've explained the difference from the programmer's perspective.
To understand it from the implementor's perspective, see <span class="smallcaps">SICP</span>'s [Chapter 4. Metalinguistic Abstraction](https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/6515/sicp.zip/full-text/book/book-Z-H-25.html#%_chap_4)
and [Chapter 5. Computing with Register Machines](https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/6515/sicp.zip/full-text/book/book-Z-H-30.html#%_chap_5),
or if we prefer to implement a more Pythonic language rather than a Lispy one, <span class="smallcaps">PAPL</span>'s [Chapter 25. Processing Programs: A First Look at Interpretation](https://papl.cs.brown.edu/2020/Processing_Programs__Parsing.html).
We can't explain everything in this textbook! We are implementing an interpreter for tensor programs, not computer programs!

Here, we re-define the matrix multiplication algorithm from [§2.1.4](#214-updating-tensors) with a native programming language,
so that the program can be executed directly on a physical processor.
`tensor_nativecpu.py`'s `mm` keeps the same docstring and the same preconditions,
but `mm` is now just a facade (i.e. a wrapper) for `mm_native`, which in turn is also a facade for the `_gemm(a,b,n,k,m)` routine imported from the `_borscht` module implemented in Rust,
taking the flat storages of $A$ and $B$ and producing the flat storage for $C$:

```python
from borscht.tensor_managed import Tensor1, full, mm as mm_managed # reuse the data structure and constructor from tensor_managed.py
from borscht._borscht import _gemm

def mm(A: Tensor1, B: Tensor1) -> Tensor1:
    (nrows, p), (p2, mcols) = A.shape, B.shape # the same preconditions for well-defined matrix multiplication..
    if len(A.shape) != 2 or len(B.shape) != 2: raise RuntimeError("self must be a matrix" if len(A.shape) != 2 else "B must be a matrix")
    if p != p2: raise RuntimeError(f"A and B shapes cannot be multiplied ({nrows}x{p} and {p2}x{mcols})")
    C = mm_native(A, B) # <--- but now we call mm_native!
    return C

def mm_native(A: Tensor1, B: Tensor1) -> Tensor1:
    (nrows, p), (p2, mcols) = A.shape, B.shape
    C = full((nrows, mcols), 0.0)
    C.storage = _gemm(A.storage, B.storage, nrows, p, mcols)
    return C

__all__ = ["Tensor1", "full", "mm"] # the same API as tensor_managed.py, exporting mm rather than mm_native
```

Now, before we implement `_gemm` in Rust, we set up the mixed Python and Rust source in `pyproject.toml` and `Cargo.toml`.

#### 2.2.4 From Managed Python to Native C (CPython API)
<small class="secnav">[$\leftarrow$ §2.2.3](#223-from-virtual-machines-to-physical-machines) [$\uparrow$ Table of Contents](#22-accelerating-matrix-multiplication-on-multi-core-processors) [§2.2.5 $\rightarrow$](#225-from-native-c-to-native-rust-rust-ffi)</small>

Now that <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` is *organized* as a package with a module system (recall the [chapter introduction](#2-the-parallelized-multidimensional-array)), we'd like to *distribute* it.
Rather than zipping and hosting the files for end-users to manually download,
we'd like to deploy the package to Python's default [package index](https://packaging.python.org/en/latest/glossary/#term-Package-Index) [pypi.org](https://pypi.org),
so that it is distributed to end-users with `pip install borscht` or `uv add borscht`.
This is done with a [*project*](https://packaging.python.org/en/latest/glossary/#term-Project), which we define with the tool-agnostic manifest file `pyproject.toml`.
Interweaving the project's [source tree](https://packaging.python.org/en/latest/glossary/#term-Project-Source-Tree) with its [specification](https://packaging.python.org/en/latest/glossary/#term-Pyproject-Metadata):

```text
borscht                                  <-- the project directory, conventionally named after the package
├── pyproject.toml                       <-- the tool-agnostic manifest file for the project
├── Cargo.toml                           <-- the manifest file for the Rust package
├── python                               <-- the source directory of the project (conventionally named src/)
│   ├── borscht                          <-- the borscht (import) package, which end users import with `import borscht`
│   │   ├── __init__.py                  <-- the borscht package's modules are initialized
│   │   ├── _borscht.cpython-315-darwin.so  <-- extension module (note the .so file name)
│   │   ├── _borscht.pyi
│   │   ├── tensor_managed.py            <-- pure module (plain old .py)
│   │   ├── tensor_nativecpu.py
│   │   ├── tensor_nativegpu.py
│   │   └── ...
│   └── tests
│       └── test_tensor_managed.py
└── rust
    ├── lib.rs
    ├── kernelscpu/mod.rs
    └── kernelsgpu/{mod,utils,host,device}.rs
```

```toml
[project]                         # in order to deploy the borscht package, we define a *project*
name = "borscht"                  # it's delicious! end users can install with pip install borscht or uv add borscht
requires-python = ">=3.15"        # released October 2026
dynamic = ["version"]             # intentionally unspecified, and dynamically populated at build time
```

To differentiate between the package manager's installation and the source code's import, the former is referred to as the
[distribution package and the latter as the import package](https://packaging.python.org/en/latest/discussions/distribution-package-vs-import-package/);
a project is often synonymous with its distribution package.

`[build-system]` configures [maturin](https://www.maturin.rs/) as our build backend, which compiles native Rust source into CPython extension modules via [pyo3](https://pyo3.rs/):

```toml
[build-system]
requires = ["maturin>=1.14,<2.0"]
build-backend = "maturin"

[tool.maturin]                    # maturin supports multiple python/rust project layouts
python-source = "python"          # we are not simply wrapping a 100% rust source with python: see mixed rust/python projects
module-name = "borscht._borscht"  # import the rust source as a submodule of borscht
exclude = ["**/__pycache__", "**/*.pyc", "**/*.pyo"]

[tool.uv]                         # rebuild the extension module automatically on an editable install whenever the rust source changes
cache-keys = [{ file = "pyproject.toml" }, { file = "Cargo.toml" }, { file = "rust/**/*.rs" }]
```

The [`cache-keys`](https://docs.astral.sh/uv/concepts/cache/#dynamic-metadata) avoid manually recompiling the native extension module with `maturin develop` every time the Rust source is modified.
See maturin's documentation on [mixed Rust/Python projects](https://www.maturin.rs/project_layout.html#mixed-rustpython-project)
and [importing Rust as a submodule](https://www.maturin.rs/project_layout.html#import-rust-as-a-submodule-of-your-project).

When we run `tensor_nativecpu.py`, a `_gemm(a,b,n,k,m)` routine is imported from the `_borscht.cpython-315-darwin.so` extension module
and executed *directly* on the physical machine. How does this work?
Enter the CPython API.

**Extending and embedding CPython.** All programming languages are domain-specific languages in some sense, and Python was no exception to the rule.
Python started out as a "scripting" language primarily meant for "glue" code.
One of the primary use cases we want for a scripting language (often implemented by an interpreter) is to be able to

1. **extend** the interpreter with accelerated code for performance critical areas, and
2. **embed** the interpreter into native code.

The first use case is effectively all deep learning frameworks (a Python veneer over natively-accelerated code),
but was true of CPython long before any deep learning frameworks entered the scene.
A lot of CPython's standard library is implemented in pure Python (for the usual self-hosted reasons),
but the mission critical modules such as `json`, `pickle`, and `decimal` are implemented in C,
because depending on the workload, native code is generally 10x, 20x, 50x faster than its virtual counterpart.
The second use case appears when a performance-critical system such as a game engine wants to enable user-authored plugins without the user having to write native code,
or perhaps when rocket software written in C++ wants astronauts to be able to write scripts more productively in Python.
Both have been possible since the early '90s thanks to CPython's [C API](https://docs.python.org/3/extending/index.html)
(see the [tutorial](https://docs.python.org/3/extending/first-extension-module.html) and the [reference manual](https://docs.python.org/3/c-api/index.html)).
Note that this is only possible with the *CPython* interpreter; it is *not* a feature of *the* Python language itself.
Moreover, both extending and embedding are *different* from simply *calling* C *from* Python,
which we can do with the standard library's `ctypes` or `cffi`, better preserving the portability of code across Python implementations.
Writing a C extension module by hand can be automated by third-party tools such as pybind/nanobind and [pyo3](https://pyo3.rs/) for C++ and Rust respectively.
`torch` and `jax` use the former, whereas <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` uses the latter.

#### 2.2.5 From Native C to Native Rust (Rust FFI)
<small class="secnav">[$\leftarrow$ §2.2.4](#224-from-managed-python-to-native-c-cpython-api) [$\uparrow$ Table of Contents](#22-accelerating-matrix-multiplication-on-multi-core-processors) [§2.2.6 $\rightarrow$](#226-from-python-to-rust)</small>

**The Rust package.** On the other side, a Rust [*package*](https://doc.rust-lang.org/cargo/appendix/glossary.html#package) is a collection of `.rs` source files and a `Cargo.toml` manifest file,
distributed in a package registry. We could publish <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht`'s Rust package to [crates.io](https://crates.io) independently of its Python package
— one use case could be the frontend for a tensor library being authored in Julia needing native acceleration.
A package has one or more [*targets*](https://doc.rust-lang.org/cargo/appendix/glossary.html#target) (a library, binary, example, test, or benchmark),
each of which corresponds to an [*artifact*](https://doc.rust-lang.org/cargo/appendix/glossary.html#artifact) for the target machine:

```toml
[package]
name = "borscht"        # it's rusty!
version = "0.1.0"       # the version for *both* the python project and the rust package
edition = "2024"        # rust's "stability without stagnation", see: https://doc.rust-lang.org/edition-guide/editions/

[lib]
name = "borscht"
path = "rust/lib.rs"
crate-type = ["cdylib"] # a dynamic library with a C interface, see: https://doc.rust-lang.org/reference/linkage.html

[dependencies]
pyo3 = "0.29.0"
```

That is all we need to configure for native acceleration on the CPU.
It's relatively simple compared to the Python package's `pyproject.toml`, because the Rust package is not aware that it's being used as a Python extension module via the CPython API!

**Rust's FFI.** <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` uses Rust rather than C/C++ for CPU accelerated code, while still maintaining the Python veneer for user productivity.
This is possible *because* Rust supports a **foreign function interface (FFI)**<span class="defnote">**FFI**</span> with the keyword `extern`.
In short, FFI is a way for a programming language A to define functions and enable programming language B to call them,
by specifying an **application binary interface (ABI)**<span class="defnote">**ABI**</span>, which affects the format of the compiled assembly code
— in particular, the "C" ABI chosen by the dominant compiler *for* the current target:

```rust
#[unsafe(no_mangle)]
pub extern "C" fn call_from_c() {
    println!("Just called a Rust function from C!");
}
```

(see [the book](https://rust-book.cs.brown.edu/ch20-01-unsafe-rust.html#calling-rust-functions-from-other-languages), [the rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#ffi-and-unwinding), and [the reference](https://doc.rust-lang.org/reference/items/external-blocks.html#abi)).
But rather than manually writing Rust code with `extern`s, we use `pyo3` so that we can simply decorate data and functions with macros.
`lib.rs` declares the `_borscht` Python module and exports the `_gemm` routine from `kernelscpu`:

```rust
use pyo3::prelude::*;
mod kernelscpu;

/// A Python module implemented in Rust.
#[pymodule]
mod _borscht {
  #[pymodule_export]
  use crate::kernelscpu::_gemm;
}
```

#### 2.2.6 From Python to Rust
<small class="secnav">[$\leftarrow$ §2.2.5](#225-from-native-c-to-native-rust-rust-ffi) [$\uparrow$ Table of Contents](#22-accelerating-matrix-multiplication-on-multi-core-processors) [§2.2.7 $\rightarrow$](#227-from-virtual-ram-to-physical-machine-memory-hierarchies)</small>

With the interop set up, `kernelscpu/mod.rs` finally transliterates our matrix multiplication algorithm from Python to Rust
(todo: `_axpy` and `_gemv`, the level 1 and level 2 <span class="smallcaps">BLAS</span> siblings of `_gemm`):

```rust
#[pyfunction]
pub fn _gemm(a: Vec<f64>, b: Vec<f64>, n: usize, k: usize, m: usize) -> Vec<f64> {
  let mut c = vec![0.0; n * m];
  for i in 0..n {
    for j in 0..m {
      for p in 0..k {
        c[i * m + j] += a[i * k + p] * b[p * m + j];
      }
    }
  }
  c
}
```

When we drive `rustc` with `maturin` rather than `cargo` via `maturin develop`, a shared object file called `_borscht.cpython-315-<TARGET>.so` is produced,
which `__init__.py` imports as a Python submodule. The leading underscore follows the [naming convention](https://peps.python.org/pep-0008/#package-and-module-names) of natively accelerated Python modules, to discourage use by end-users:

```python
from . import _borscht  # recall that the name was configured in pyproject.toml with [tool.maturin].module-name
from ._borscht import *
```

Setting `SHELANG=ISL` swaps this accelerated `mm` in behind `import borscht`, without changing a single line of user code.

#### 2.2.7 From Virtual RAM to Physical Machine Memory Hierarchies
<small class="secnav">[$\leftarrow$ §2.2.6](#226-from-python-to-rust) [$\uparrow$ Table of Contents](#22-accelerating-matrix-multiplication-on-multi-core-processors) [§2.3 $\rightarrow$](#23-from-multiplying-to-decomposing-matrices)</small>

(todo)

---

<!-- todo (File 6. Abstracted Accelerated Tensor, tensor_native.py): abstract device acceleration with Allocator, Storage, Device, Kernel, Dispatcher, and Iterator concepts (ASL).

class Tensor():
    def __init__(self):
        raise NotImplementedError("todo")

class Storage():
    def __init__(self):
        raise NotImplementedError("todo")

todo: Transforms, Reductions, and Broadcasts -->

### 2.3 From Multiplying to Decomposing Matrices
<small class="secnav">[$\leftarrow$ §2.2](#22-accelerating-matrix-multiplication-on-multi-core-processors) [$\uparrow$ Table of Contents](#table-of-contents) <span></span></small>

1.3.1 param est/percep

Neural networks although artificial, are biologically inspired by the brain in the same way that the plane is inspired by the bird.
The brain's neurons have dendrites to receive incoming signals from other neurons, synapses that strengthen or dampen such signal, and axons to carry outgoing signals to the other neurons. While the dendrites and axons serve as input and output, it is the synapses that determine the actual strength of signal. The biological neuron's synapses are mathematically modeled as a **perceptron**<span class="defnote" data-refine="perceptron">**perceptron**</span>'s **weights**<span class="defnote">**weights**</span> and **biases**<span class="defnote">**biases**</span>, and moreover,
because these weights and biases *characterize* or *determine* the function, they are called **parameters**<span class="defnote" data-refine="parameters">**parameters**</span>.
We now transition from counting the relative frequency estimate of non-parametric histograms like the Ngram to optimizing the **maximum likelihood estimate**<span class="defnote">**maximum likelihood estimation**</span> of parametric models like the Perceptron,
known as **parameter estimation**<span class="defnote">**parameter estimation**</span>. This provides the foundation necessary for training models with millions, billions, and trillions of parameters.

1.3.2 analytic geom as array prog

Perceptrons, which consist of parameters *weights* and *biases* are the foundational unit of the neural network.
*Parameterizing* the architecture with a *Perceptron* is the first of three steps in a process we call the Design Recipe 2.0. The second step, is to score it's parameters. And the third, to optimize the score. However, before we proceed to step two,
let us understand even *with* a good set of estimated parameters (that is after scoring and optimizing them),
*what* does the perceptron even do? For that, we need to expand our vocabulary of continuous mathematics which only consists of probability theory to also include *linear algebra*.

1.3.4 lin alg as array programming (dot product)

1.3.3 scoring of sw2.0 (mean squared error, loss space, gaussian distributed error)
Perceptrons, which consist of parameters *weights* and *biases* are the foundational unit of the neural network.
Step  <span class="okabe-red recipe-step">①</span>  of the Design Recipe 2.0 is to parameterize the architecture, in this case, a discrminant function.
Doing so with a Perceptron means producing a *similarity* score by evaluating the *dot product* — algebraically, as a *weighted sum* of coordinates, and geometrically, as the product of length and angle — of the given one hot input vector with the *parameterized weight vector*, followed by separating the output space $\R^|V|$ into $|V|$ *decision regions* with a *decision boundary* via Iverson bracket. Let us now proceed to step <span class="okabe-red recipe-step">②</span> of the Design Recipe 2.0. That is, *scoring* the weight vector parameter $w$.

1.3.3 optimiz of sw2.0

Perceptrons, which consist of parameters *weights* and *biases* are the foundational unit of the neural network.
Step <span class="okabe-red recipe-step">①</span> of the Design Recipe 2.0 is to parameterize the architecture, in this case, a discrminant function.
We completed step one by selecting a Perceptron, producing a *similarity* score of one input vectors with parameterized weight vectors via *dot product*, and discriminating the output space with an Iverson bracket.
Step <span class="okabe-red recipe-step">②</span> of the Design Recipe is to score the parameters.
We completed stee two by using the *mean squared loss*, which we derived from the *likelihood* of data
by reintroducing stochasticity into the model with an *error* or *noise* term that was randomly distributed according to a *Gaussian* distribution.
We are now ready for the final step <span class="okabe-red recipe-step">③</span> of the Design Recipe. That is, to *optimize* the score. Since our score of the mean squared error is the negative log likelihood, finding the parameter that <span class="defnote">**minimization**</span>**minimizes** the score is equivalent to <span class="defnote">**maximum likelihood estimation**</span>**maximizing the likelihood**. We will <span class="defnote">**direct optimization**</span>**directly optimize** the loss by taking it's <span class="defnote">**derivative**</span>**derivative** which measures <span class="defnote">**sensitivity**</span>**sensitivity** or <span class="defnote">**rate of change**</span>**rate of change** and setting it to zero, and solving for $\mathbf{w}$.

i1.1 real functions and their approximations

i1.2 vector spaces and their linear transformations

i1.3 probability spaces and their distributions

2.1 from logical shapes to physical storage

<div class="dropcap">

</div>

2.2 accelerating matrix multiplication

<div class="dropcap">

</div>

2.3 from multiplying to decomposing matrices

<div class="dropcap">

</div>




<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

<div class="order-unit" data-chapter="3" data-track="architecture"></div>

## 3. Self-Supervised Sequence Modeling with Deep Networks

> In which we pick up where we left off from the pre-history of deep learning (1948-2003) and transition from feature engineering to automatic or end-to-end representation learning, effectively rediscovering the age of research which took place from 2012 to 2019. We continue training auto-regressive language models using the deep learning framework <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` but with various inductive biases and various optimizers. In [Chapter 4](#4-the-engine-of-automatic-differentiation) we extend the implementation of <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` from a numerical linear algebra library to deep learning framework.

### 3.1 Learning Static Representations with Feedforward
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#table-of-contents) [§3.2 $\rightarrow$](#32-learning-long-sequences-and-dependencies-with-recurrence-and-convolutions)</small>

> <img src="./assets/nabla.webp" alt="" style="float: left; width: 75px; margin: 0 1em 0 0;"> In which we transition from feature engineering to representation learning, which focuses on learning distributional representations automatically with deep nets; introduce such deep nets as multi-layer perceptrons, the non-linear extensions of linear models with the <span class="mod">ReLU</span> and <span class="mod">Embed</span> primitives; transition our optimization techniques to handle non-linear functions with iterative descent methods. <br style="clear: both;">

<div class="toc">

- [3.1 Learning Static Representations with FFNs]()
  - [3.1.1 From Feature Engineering to Representation Learning]()
  - [3.1.2 From Linear Perceptrons to Non-Linear Multi Layer Perceptrons]()
  - [3.1.3 From Direct to Iterative Optimization](#313-from-direct-to-iterative-optimization)

</div>

#### 3.1.1 From Feature Engineering to Representation Learning
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#31-learning-static-representations-with-feedforward) [§3.1.2 $\rightarrow$](#312-from-linear-perceptrons-to-non-linear-multi-layer-perceptrons)</small>

<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS224N: NLP with Deep Learning | Lecture 1 - Intro and Word Vectors](https://www.youtube.com/watch?v=DzpHeXVSC5I&list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D&index=1)*</span>

<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS224N: NLP with Deep Learning | Lecture 2 - Word Vectors and Language Models](https://youtu.be/DzpHeXVSC5I?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D&t=1702)*</span>

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/wjZofJX0v4M?si=6GPGcxx1VQo6VVY0&amp;start=443" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

Namely, in [§3.1.2 From Localist to Distributional Representations](#312-from-localist-to-distributional-representations),
we cover XYZ and in [§3.1.3 From Linear Perceptrons to Non-Linear Multi Layer Perceptrons](#313-from-linear-perceptrons-to-non-linear-multi-layer-perceptrons).
we increase the expressivity of model architecture from linear perceptrons otherwise known as single-layer networks to non-linear **multi-layer perceptrons**<span class="defnote">**multi-layer perceptron**</span> or **deep neural networks**<span class="defnote">**deep neural network**</span>.
Moreover, because deep networks $f_{\theta}$ are no longer linear, in [§3.1.4 From Direct to Iterative Optimization](#314-from-direct-to-iterative-optimization) we transition from from direct optimizatio methods that solve for the exact solution to iterative ones that solve for approximate solutions.



| 2.0 goal | 2.0 method ([Chapter 1](#1-sequence-learning-with-single-layer-networks), [Chapter 2](#2-the-parallelized-multidimensional-array)) | 2.0 method ([Chapter 3](#3-self-supervised-sequence-modeling-with-deep-networks), [Chapter 4](#4-the-engine-of-automatic-differentiation)) |
|---|---|---|
| evaluation | next-token prediction with stochastics of probability theory and compression of information theory | next-token prediction with stochastics of probability theory and compression of information theory |
| architecture | linear single-layer perceptron with dimensionality of linear algebra | non-linear multi-layer perceptron with dimensionality of linear algebra |
| optimizers | direct solvers with linear systems of linear algebra | iterative solvers with approximation of differential calculus |
systems | speed of light acceleration with rooflines of cpus | speed of light acceleration with rooflines of gpus |

In [Chapter 3. Self-Supervised Pre-Training with Deep Networks](#3-self-supervised-sequence-learning-with-deep-networks),
we will implement different neural network architectures that all express various **inductive biases**<span class="defnote">**inductive biases**</span>. Such inductive biases were all explored during the *2012-2019* time period of what is coloquially known as the **age of research**<span class="defnote">**age of research**</span>. Keeping the goal of next-token prediction constant, we start from the standard **feedforward neural networks**<span class="defnote">**FFN**</span> (<span class="smallcaps">FFN</span>),
and then transition to more novel architectures such as **convolutional neural networks**<span class="defnote">**CNN**</span> (<span class="smallcaps">CNN</span>),
**recurrent neural networks**<span class="defnote">**RNN**</span> (<span class="smallcaps">RNN</span>), and finally, **generative pre-trained transformers**<span class="defnote">**GPT**</span> (<span class="smallcaps">GPT</span>),
specifically by reproducing <span class="smallcaps">GPT-2</span><span class="sidenote-number"></span><span class="sidenote">*Presented in [Language Models are Unsupervised Multitask Learners (Radford et al. 2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)*</span> following <span class="smallcaps">Nanogpt</span>.
Because deep neural networks are no longer linear functions of their parameters,
we will need to transition from direct methods to iterative ones with descent-based searches.
Starting from **gradient descent**<span class="defnote">**gradient descent**</span>,
**momentum**<span class="defnote">**momentum**</span>,
**weight decay**<span class="defnote">**weight decay**</span>,
**AdamW**<span class="defnote">**AdamW**</span>.

Then, in [Chapter 4. The Engine of Automatic Differentiation](#4-the-engine-of-automatic-differentiation),
we will evolve the implementation of <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht`](https://github.com/j4orz/borscht) from a numerical linear algebra library like <span class="smallcaps">Numpy</span>
from [Chapter 2. The Multidimensional Parallelized Tensor](#2-the-parallelized-multidimensional-array) into
a full blown batteries-included deep learning framework like <span class="smallcaps">TORCH</span> which will be able to run the training and inference of the said nets just trained in [Chapter 3]().
This means implementing the optimizers for neural network primitives whose evaluations are accelerated with massively parallel processors known as **graphics processing units**<span class="defnote">**GPU**</span> (<span class="smallcaps">GPUs</span>)
and whose gradients are automatically evaluated with an **automatic differentation**<span class="defnote">**automatic differentiation**</span> engine.

<div class="dropcap">

$$
\begin{aligned}
&\mathscr{L}(\theta) := \overbrace{\ell(\hat{y}, y)}^{\text{step two}} \circ \overbrace{f_{\theta}(x)}^{\text{step one}} \\
\overbrace{ \underset{\theta} \argmin}^{\text{step three}} \, &\mathscr{L}(\theta)
\end{aligned}
$$

</div>


#### 3.1.2 From Linear Perceptrons to Non-Linear Multi Layer Perceptrons
<small class="secnav">[$\leftarrow$ §3.1.1](#311-from-feature-engineering-to-representation-learning) [$\uparrow$ Table of Contents](#31-learning-static-representations-with-feedforward) [§3.1.3 $\rightarrow$](#313-from-direct-to-iterative-optimization)</small>

<div class="dropcap">

Linear models such as a single layer of perceptrons are used to program the software 2.0 of machine learning,
whereas **non-linear models**<span class="defnote">**non-linear models**</span> such as **multi-layer perceptrons**<span class="defnote">**multi-layer perceptrons**</span> are used to program the software 2.0 of deep learning. We will compose the primitives of <span class="mod">Embed</span>, <span class="mod">Linear</span>, and <span class="mod">RelU</span> together to form a deep neural network.

</div>

<div class="dropcap">

<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS109 | Deep Learning | Lecture 25](https://www.youtube.com/watch?v=MSfI6TTgyl4&list=PLoROMvodv4rOpr_A7B9SriE_iZmkanvUg&index=26)*</span>

<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS229 Machine Learning | Lecture 7: Neural Networks (Architecture)](https://www.youtube.com/watch?v=fRM41w9jzQo&list=PLaqpC4kq8Gpw&index=7)*</span>


<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS229 Machine Learning | Lecture 13: LLMs, Next-Word Prediction Loss](https://www.youtube.com/watch?v=lNTajqxxOn4&list=PLaqpC4kq8Gpw&index=14)*</span>
</div>

*Forward Pass*

The functions of deep neural networks will take the form of $f(\mathbf{x}):= g \circ \phi(\mathbf{x})$
with $g$ being a linear classifier on feature extractor

$$
\begin{aligned}
\phi&: \reals^{d_1} \to \reals^{d_n} \\
\phi(\mathbf{x})&:= h^{[l]} \circ h^{[l-1]} \circ \cdots h^{[1]} \circ h^{[0]}(\mathbf{x})
\end{aligned}
$$
where $l$ is the number of compositional *layers*, and each intermediate function $h^{[i]}$ has the form of $h^{[i]}: \reals^{d_i} \to \reals^{d_{i+1}}$.

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/aircAruvnKk?si=fx6nMsSz_2ehG9DP"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

<span class="fa-svg video-icon"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free (Icons: CC BY 4.0) --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span>[But what is a neural network? | Deep learning chapter 1 (3Blue1Brown 2017)](https://youtu.be/IHZwWFHWa-w?si=0Rn6f86aVCGYZ5zD)


The next natural question to ask then is whether the logistic regression model is considered a deep neural network?
The answer is that technically *yes*, it can be considered a *degenerative* deep neural network with $0$ *hidden layers*<span class="sidenote-number"></span><span class="sidenote">*In the same way that a *list* can be considered a degenerative binary tree or graph*</span>.
These so-called hidden layers automate the construction of the *representation* through *learning*,
so that the model not only discovers the mapping from representation to output, but also the representation itself.
The functions of deep neural networks will take the form of $f(\mathbf{x}):= g \circ \phi(\mathbf{x})$
with $g$ being a linear classifier on feature extractor
$\phi: \reals^{d_1} \to \reals^{d_n}$,
$\phi(\mathbf{x}):= h^{[l]} \circ h^{[l-1]} \circ \cdots h^{[1]} \circ h^{[0]}(\mathbf{x})$
where $l$ is the number of compositional *layers*, and each intermediate function $h^{[i]}$ has the form of $h^{[i]}: \reals^{d_i} \to \reals^{d_{i+1}}$.
Each hidden layer successively and gradually lifts the complexity and abstraction of the data's representation.

**Together, these two aspects of learning *non-linear*, *representations* form the essence of *deep learning*.**

<div class="full-bleed">
<div class="dual">

<img class="multiclass_logisticregression" src="./assets/multiclass_logisticregression.webp" alt="">
<img class="ffn" src="./assets/ffn.webp" alt="">

</div>
</div>

<div class="full-bleed">
<div class="dual">

<img class="multiclass_logisticregression_circuit" src="./assets/multiclass_logisticregression_circuit.webp" alt="">
<img class="ffn_circuit" src="./assets/ffn_circuit.webp" alt="">

</div>
</div>

<img class="ffn_matmul" src="./assets/ffn_matmul.webp" alt="">

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/-at7SLoVK_I?si=Nss5IlHjEMIgVo92" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

{{#nb 3.1_ffn_torch.ipynb:1}}

To summarize, in order to transition from manually handcrafting features to automatically learning them,
we transition our model parameterizations from single layer to multi-layer perceptrons with non-linearities
that learn a progressive sequence of semantically meaningful linear transformations and bases upon optimization (which we'll learn and implement in [3.1.3 From Direct to Iterative Optimization](#313-from-direct-to-iterative-optimization)).
In fact, because of such non-linearities, multi-layer perceptrons can in theory approximate any function as stated by the universal approximation theorem<span class="sidenote">*This is the software 2.0 parallel to software 1.0' turing machines which are capable of universal computation. See [https://en.wikipedia.org/wiki/Universal_Turing_machine](https://en.wikipedia.org/wiki/Universal_Turing_machine)*</span>.
Put shortly, a multi-layer perceptron is

$$
\begin{aligned}
f_\theta : V &\xrightarrow{\;I\;} \R^{|V|}
  \xrightarrow{\;W_1\;} \R^{d}
  \xrightarrow{\;\varphi\;} \R^{d}
  \xrightarrow{\;W_2\;} \R^{|V|}
  \xrightarrow{\;\operatorname{softmax}\;} \Delta^{|V|} \\
x &\mapsto \operatorname{softmax} \circ W_2 \circ \varphi \circ W_1 \circ I(x)
\end{aligned}
$$

where $W_1$ and $W_2$ are supported by $\R^{d \times |V|}$ and $\R^{|V| \times d}$ respectively, $\varphi(\cdot) := \tanh(\cdot) = \sinh(\cdot) / \cosh(\cdot) = \exp(x)-\exp(-x) / \exp(x)+ \exp(-x)$,
and of course $\text{softmax}(z)_i = \exp(z_i) / \sum_{j=1}^{k} \exp(z_j)$.
To score such parameters, we continue to maintain the cross entropy loss because the overall classification from input to output space remains unchanged.
That is, the function we'd like to recover is a next-token predictor that categorizes a possible next output token given an input sentence,
and so the cross entropy loss of such a model is,

$$
\begin{aligned}
\ell: \Delta^{|V|} \times \Delta^{|V|} &\to \R \\
      (p,q) &\mapsto p(x)\log q(x)
\end{aligned} \\
\begin{aligned}
\mathscr{L}: \Theta &\to \R \\
             \theta &\mapsto - \frac{1}{n}\sum\limits_{(x^{(i)},y^{(i)})} \ell\big[I(y^{(i)}), f_{\theta}(x^{(i)})\big]
\end{aligned} \\
$$

where $\theta := (W_1, W_2)$ and so $\Theta = \R^{d} \times \R^{d}$.
Now that we've parameterized next-token prediction with a multi-layer perceptron
and have scored such parameters with the cross-entropy loss, let us move on to it's optimization.

#### 3.1.3 From Direct to Iterative Optimization
<small class="secnav">[$\leftarrow$ §3.1.2](#312-from-linear-perceptrons-to-non-linear-multi-layer-perceptrons) [$\uparrow$ Table of Contents](#31-learning-static-representations-with-feedforward) [§3.2.1 $\rightarrow$](#321-taylor-series-and-their-derivatives-gradients-and-hessians)</small>

<div class="dropcap">

Direct optimization methods used to optimize the parameters of a linear perceptron
such as iterative reweighted least squares will not work for the parameterized family of non-linear multi-layer perceptrons.
Consider a parameterization of the multilayer perceptron and scoring such parameters with the cross entropy loss.
That is,

</div>

<div class="dual">

$$
\begin{aligned}
f_\theta :V &\to \R^{|V|} \\
x &\mapsto \operatorname{softmax} \circ W_2 \circ \varphi \circ W_1 \circ I(x)
\end{aligned} \\

\begin{aligned}
\ell: \Delta^{|V|} \times \Delta^{|V|} &\to \R \\
      (p,q) &\mapsto p(x)\log q(x)
\end{aligned} \\

\begin{aligned}
\mathscr{L}: \Theta &\to \R \\
\theta &\mapsto - \frac{1}{n}\sum\limits_{(x^{(i)},y^{(i)})} \ell\big[I(y^{(i)}), f_{\theta}(x^{(i)})\big]
\end{aligned}
$$

```python
import borscht
import borscht.nn as nn
import borscht.nn.functional as F

class Linear(nn.Module):
  def __init__(self, Di: int, Do: int):
    self.W_DiDo = borscht.randn((Di,Do))
    self.b_Do = borscht.randn((Do))

  def __call__(self, x_Di: borscht.Tensor):
    out_Do = x_Di @ self.W_DiDo
    if self.b_Do is not None:
      out_Do += self.b_Do

    return out

class Tanh():
  def __call__(self, X_BD: borscht.Tensor):
    return borscht.tanh(X_BD)

V = 2
T = 1
E = 10

model = [Linear(T*E, D), Tanh()]
yhat = model(x)
loss_scalar = F.cross_entropy(yhat,y)
```

</div>

Similar to the linear perceptron used as a probabilistic model, the direct method of gaussian elimination does not suffice.
Why so? (insert explanation)

<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS229 Machine Learning | Lecture 8: Neural Networks 2 (Backprop)](https://www.youtube.com/watch?v=ne2ngVAoMG8&list=PLaqpC4kq8Gpw&index=8)*</span><span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS224N: NLP with Deep Learning | Lecture 3 - Backpropagation, Neural Network](https://www.youtube.com/watch?v=HnliVHU2g9U&list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D&index=3)*</span>

Rather than find the optimal set of parameters $\theta$ in closed form solution directly,
we need to transition our optimization method from an **iterative**<span class="defnote">**iterative optimization**</span> one that incrementally finds increasingly better approximations of the optimum with a sequence $[\theta^{(1)}, \theta^{(2)}, \dots, \theta^{(t)}]$ that takes $t$ steps. Take a look at the 3Blue1Brown visual lecture below for an intuition pump on where we're going this chapter.

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/IHZwWFHWa-w?si=ZRADNXbpRFy99oMp"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

Similarly, before we iteratively optimize the original cross entropy loss function of our multi-layer perceptron which produces a real-valued score for many parameters that have support in d-dimensional Euclidean space, let us consider loss functions of the one and two dimensional case first.
That is, consider some arbitrary non-linear loss function that scores a single parameter

<div class="dual">

$$
\begin{aligned}
\mathscr{L}: \R &\to \R \\
              \theta &\mapsto 0.05(\theta+2)^{2}(\theta-1)^{2}(\theta-3)^{2}+0.3
\end{aligned}
$$

```python
import borscht
def my_1dloss(theta: borscht.Tensor) -> borscht.Tensor:
    loss_scalar = borscht.Tensor(
                    ((theta+2)**2 *
                    (theta-1)**2 *
                    (theta-3)**2) + 0.3
                  )
    return loss_scalar

theta_scalar = borscht.randn()
my_1dloss_scalar = my_1dloss(theta_scalar())
```

</div>

as well as it's corresponding plot of a **curve**<span class="defnote">**curve**</span>

<div class="dual">

```python
import matplot
plt.plot(my_1dloss)
```

(insert plot)

</div>

Instead of solving for the $\theta$ that minimizes $\mathscr{L}$ in closed-form directly, we can solve so iteratively.
Recalling the **derivative's**<span class="defnote" data-refine="derivative">**derivative**</span> geometric perspective from high school calculus,
the derivative of a function *at* a certain point is the line **tangent**<span class="defnote">**tangent**</span> to the output,
which is the instantaneous rate of change between two points of a **secant**<span class="defnote">**secant**</span> line.
This secant line corresponds to the analytical perspective of the **derivative**<span class="defnote" data-refine="derivative">**derivative**</span> defined by the **limit**<span class="defnote">**limit**</span>.

Geometrically speaking, starting from some randomly initialized parameter $\theta$ with `borscht.randn(todo)`,
we can take iterative steps $[\theta^{(1)}, \theta^{(2)}, \dots, \theta^{(t)}]$ towards the minimum by __.

Now, consider another arbitrary non-linear loss function that scores not a single parameter, but rather two parameters

<div class="dual">

$$
\begin{aligned}
\mathscr{L}: \R^2 &\to \R \\
              (\theta_1, \theta_2) &\mapsto 0.05(\theta+2)^{2}(\theta-1)^{2}(\theta-3)^{2}+0.3
\end{aligned}
$$

```python
import borscht
def my_1dloss(theta: borscht.Tensor) -> borscht.Tensor:
    loss_scalar = borscht.Tensor(
                    ((theta+2)**2 *
                    (theta-1)**2 *
                    (theta-3)**2) + 0.3
                  )
    return loss_scalar

theta_scalar = borscht.randn()
my_1dloss_scalar = my_1dloss(theta_scalar())
```

</div>

as well as it's corresponding plot of a **surface**<span class="defnote">**surface**</span>

**gradient**<span class="defnote">**gradient**</span> with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.grad()`

**derivative**<span class="defnote" data-refine="derivative">**derivative**</span> defined by the **limit**<span class="defnote">**limit**</span> as a linear operator

<div class="dual">

```python
import matplot
plt.plot(my_1dloss)
```

(insert plot)

</div>

{{#nb 3.1_ffn_torch.ipynb:2}}

#### 3.2.1 Taylor Series and their Derivatives, Gradients, and Hessians

<small class="secnav">[$\leftarrow$ §3.1.3](#313-from-direct-to-iterative-optimization) [$\uparrow$ Table of Contents](#31-learning-static-representations-with-feedforward) [§3.2.2 $\rightarrow$](#322-first-order-optimization)</small>



<div class="dropcap">

Lorem ipsum<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [MIT 6.7960 Deep Learning: Lec 07. Scaling Rules for Optimization](https://www.youtube.com/watch?v=VcGPE4s_oNw&list=PLUl4u3cNGP63URZnh5iqBzDTDYPUTQT-8&index=7)*</span> dolor sit amet, consectetur adipiscing elit. Proin finibus interdum arcu, ut venenatis dolor rutrum eget. Nulla nec urna tellus. Donec sollicitudin hendrerit sollicitudin. Proin sagittis, velit commodo congue rhoncus, metus turpis hendrerit nisi, a accumsan quam ante ultricies sem. Orci varius natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Ut aliquet ut justo non posuere. Quisque in rutrum nunc. Phasellus vehicula tortor mi, vehicula placerat diam ultrices eget. Aliquam et consequat eros, quis fermentum tortor. Sed eu nisl viverra, auctor velit vel, elementum ante. Orci varius natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Proin aliquet metus sit amet nulla cursus maximus in feugiat mi. Praesent vehicula magna sed scelerisque elementum. Nulla euismod rutrum turpis sed hendrerit.

</div>

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/BLkz5LGWihw?si=Uyk2WN3tcijUegl6" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/3d6DsjIBzJ4?si=8XYrvIfDLxLmj0jz" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

#### 3.2.2 First Order Optimization <!-- steepest descent, gradient descent -->

<small class="secnav">[$\leftarrow$ §3.2.1](#321-taylor-series-and-their-derivatives-gradients-and-hessians) [$\uparrow$ Table of Contents](#31-learning-static-representations-with-feedforward) [§3.2.3 $\rightarrow$](#323-second-order-optimization)</small>

#### 3.2.3 Second Order Optimization <!-- Newton's Method, gauss newton method -->

<small class="secnav">[$\leftarrow$ §3.2.2](#322-first-order-optimization) [$\uparrow$ Table of Contents](#31-learning-static-representations-with-feedforward) [§3.2.4 $\rightarrow$](#324-momentum)</small>

#### 3.2.4 Momentum

<small class="secnav">[$\leftarrow$ §3.2.3](#323-second-order-optimization) [$\uparrow$ Table of Contents](#31-learning-static-representations-with-feedforward) [§3.2.5 $\rightarrow$](#325-weight-decay)</small>

#### 3.2.5 Weight Decay

<small class="secnav">[$\leftarrow$ §3.2.4](#324-momentum) [$\uparrow$ Table of Contents](#31-learning-static-representations-with-feedforward) [§3.2 $\rightarrow$](#32-learning-long-sequences-and-dependencies-with-recurrence-and-convolutions)</small>

### 3.2 Learning Long Sequences and Dependencies with Recurrence and Convolutions
<small class="secnav">[$\leftarrow$ §3.1](#31-learning-static-representations-with-feedforward) [$\uparrow$ Table of Contents](#table-of-contents) [§3.3 $\rightarrow$](#33-learning-dynamic-representations-with-attention)</small>

Lorem ipsum dolor sit amet, consectetur adipiscing elit. Proin finibus interdum arcu, ut venenatis dolor rutrum eget. Nulla nec urna tellus. Donec sollicitudin hendrerit sollicitudin. Proin sagittis, velit commodo congue rhoncus, metus turpis hendrerit nisi, a accumsan quam ante ultricies sem. Orci varius natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Ut aliquet ut justo non posuere. Quisque in rutrum nunc. Phasellus vehicula tortor mi, vehicula placerat diam ultrices eget. Aliquam et consequat eros, quis fermentum tortor. Sed eu nisl viverra, auctor velit vel, elementum ante. Orci varius natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Proin aliquet metus sit amet nulla cursus maximus in feugiat mi. Praesent vehicula magna sed scelerisque elementum. Nulla euismod rutrum turpis sed hendrerit.
Straight line from feedforwards, recurrence, convolution, and attention.
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Deep Learning Summer School 2016 Deep Natural Language Understanding (Kyunghyun Cho)](https://www.youtube.com/watch?v=K_zKimkoVk8)*</span>
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [NYU Deep Learning 2020 Lecture 6: CNN applications, RNN, and attention (Yann Lecun)](https://www.youtube.com/watch?v=K_zKimkoVk8)*</span>


**recurrence**<span class="defnote">**recurrence**</span>
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Deep Learning Summer School 2016 Recurrent Neural Networks (Yoshua Bengio)](https://www.youtube.com/watch?v=xK-bzjIQkmM)*</span>
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Sequence to Sequence Learning with Neural Networks (Sutskever et al.,)](https://www.youtube.com/watch?v=XiidVM_uFCI)*</span>

#### 3.2.X Long Dependencies with Convolution
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#32-learning-long-sequences-and-dependencies-with-recurrence-and-convolutions) [§3.3 $\rightarrow$](#33-learning-dynamic-representations-with-attention)</small>

Lorem ipsum dolor sit amet, consectetur adipiscing elit. Proin finibus interdum arcu, ut venenatis dolor rutrum eget. Nulla nec urna tellus. Donec sollicitudin hendrerit sollicitudin. Proin sagittis, velit commodo congue rhoncus, metus turpis hendrerit nisi, a accumsan quam ante ultricies sem. Orci varius natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Ut aliquet ut justo non posuere. Quisque in rutrum nunc. Phasellus vehicula tortor mi, vehicula placerat diam ultrices eget. Aliquam et consequat eros, quis fermentum tortor. Sed eu nisl viverra, auctor velit vel, elementum ante. Orci varius natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Proin aliquet metus sit amet nulla cursus maximus in feugiat mi. Praesent vehicula magna sed scelerisque elementum. Nulla euismod rutrum turpis sed hendrerit.

**convolution**<span class="defnote">**convolution**</span>
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [SANE2017: Neural Discrete Representation Learning (Aäron van den Oord)](https://www.youtube.com/watch?v=pwQ0l4hFCVI&list=PLaqpC4kq8Gpw&index=15)*</span>

### 3.3 Learning Dynamic Representations with Attention
<small class="secnav">[$\leftarrow$ §3.2](#32-learning-long-sequences-and-dependencies-with-recurrence-and-convolutions) [$\uparrow$ Table of Contents](#table-of-contents) <span></span></small>

> In which we transition from long-range depencies of recurrent neural nets to the ___ of transformer-based neural nets.

Lorem ipsum dolor sit amet, consectetur adipiscing elit. Proin finibus interdum arcu, ut venenatis dolor rutrum eget. Nulla nec urna tellus. Donec sollicitudin hendrerit sollicitudin. Proin sagittis, velit commodo congue rhoncus, metus turpis hendrerit nisi, a accumsan quam ante ultricies sem. Orci varius natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Ut aliquet ut justo non posuere. Quisque in rutrum nunc. Phasellus vehicula tortor mi, vehicula placerat diam ultrices eget. Aliquam et consequat eros, quis fermentum tortor. Sed eu nisl viverra, auctor velit vel, elementum ante. Orci varius natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Proin aliquet metus sit amet nulla cursus maximus in feugiat mi. Praesent vehicula magna sed scelerisque elementum. Nulla euismod rutrum turpis sed hendrerit.

**attention**<span class="defnote">**attention**</span>
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS224N: NLP with Deep Learning 2019 Lecture 14 – Transformers and Self-Attention (Ashish Vaswani)](https://www.youtube.com/watch?v=5vcj8kSwBCY)*</span>
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Attentional Neural Networks (Łukasz Kaiser)](https://www.youtube.com/watch?v=rBCqOTEfxvg)*</span>
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Cognitive Computational Neuroscience 2017 Deep learning and Backprop in the Brain (Yoshua Bengio)](https://youtu.be/W86H4DpFnLY?si=4Zal_5nWIoQn-L5d&t=880)*</span>
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [ScaledML Conference 2019 (Ilya Sutskever)](https://www.youtube.com/watch?v=T0I88NhR_9M)*</span>

<div class="toc">

- [3.5 Learning Dynamic Representations with GPTs](#35-learning-dynamic-representations-with-gpts)
  - [3.5.1 Dynamic Embeddings with Attention]()
  - [3.5.2 Storing Facts with FFN]()
  - [3.5.2 Embedding $W_{E}$ and Unembedding $W_{U}$]()
  - [3.5.3 Optimizing Loss with AdamW on Cross Entropy]()

</div>

#### 3.5.1 Dynamic Embeddings with Attention
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#33-learning-dynamic-representations-with-attention) [§3.5.2 $\rightarrow$](#352-storing-facts-with-ffn)</small>

<div class="dropcap">

Attention is all you need.
**static embeddings**<span class="defnote">**static embeddings**</span>
**dynamic embeddings**<span class="defnote">**dynamic embeddings**</span>
<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS229 Machine Learning Lecture 14: Transformers, In-Context Learning](https://www.youtube.com/watch?v=pwQ0l4hFCVI&list=PLaqpC4kq8Gpw&index=15)*</span>

<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CME295 Transformers & LLMs | Lecture 1 - Transformer
](https://www.youtube.com/watch?v=Ub3GoFaUcds&list=PLoROMvodv4rOCXd21gf0CF4xr35yINeOy&index=3)*</span>

<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Stanford CS25: V2 I Introduction to Transformers w/ Andrej Karpathy](https://www.youtube.com/watch?v=MSfI6TTgyl4&list=PLoROMvodv4rOpr_A7B9SriE_iZmkanvUg&index=26)*</span>

</div>

fluffy blue creature roamed the verdant forest.
Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://bbycroft.net/llm"  title="nanogpt visualization" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>
<small>nanogpt visualization from [https://bbycroft.net/llm](https://bbycroft.net/llm)</small>

Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/eMlx5fFNoYc?si=ts7j0ceSy-NbJMNg&amp;start=100" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

microgpt: https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95


```python
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        D, H = config.n_embd, config.n_head
        self.ln_1 = nn.LayerNorm(D)
        self.attn = MHA(config)
        self.mlp = FFN(config) # .mlp for HF
        self.ln_2 = nn.LayerNorm(D)

    def forward(self, X_BTD):
        # residuals:
        # - (He et al. 2015 https://arxiv.org/abs/1512.03385)
        # - (Elhage et al. 2021 https://transformer-circuits.pub/2021/framework/index.html)
        X_BTD = X_BTD + self.attn(self.ln_1(X_BTD))
        X_BTD = X_BTD + self.mlp(self.ln_2(X_BTD))
        return X_BTD

class MHA(nn.Module):
    def __init__(self, config):
        super().__init__()
        T, D, H = config.block_size, config.n_embd, config.n_head
        assert D % H == 0

        self.H = H

        self.c_attn = nn.Linear(D, 3 * D)
        self.c_proj = nn.Linear(D, D)
        self.c_proj.GPT2_SCALE_INIT = 1
        self.register_buffer('bias', torch.tril(torch.ones(T, T)).view(1, 1, T, T)) # tril -> bias for HF

    def forward(self, X_BTD):
        B,T,D = X_BTD.shape
        H = self.H
        # 1. project to learned QKV subspaces Q=WqX, K=WkX, V=WvX
        Wq_DK, Wk_DK, Wv_DK = self.c_attn(X_BTD).split(D, dim=2)
        Q_BHTK, K_BHTK, V_BHTK = Wq_DK.view(B, T, H, D // H).transpose(1, 2), Wk_DK.view(B, T, H, D // H).transpose(1, 2), Wv_DK.view(B, T, H, D // H).transpose(1, 2)

        # 2. evaluate scores A(QKV) = softmax(QK^T/sqrt(d_k))V
        # A_BHTT = Q_BHTK @ K_BHTK.transpose(-2, -1) * (1.0 / math.sqrt(K_BHTK.size(-1)))
        # A_BHTT = A_BHTT.masked_fill(self.bias[:, :, :T, :T]==0, float('-inf'))
        # A_BHTT = F.softmax(A_BHTT, dim=-1) # todo, when dim=-1?
        # S_BHTD = A_BHTT @ V_BHTK
        S_BHTD = F.scaled_dot_product_attention(Q_BHTK, K_BHTK, V_BHTK, is_causal=True)

        # 3. contextualize the embeddings
        S_BTD = S_BHTD.transpose(1, 2).contiguous().view(B, T, D) # performs cat
        S_BTD = self.c_proj(S_BTD)

        return S_BTD
```

<!-- <div class="full-bleed">
<iframe height="750px" loading="lazy" src="https://www.youtube.com/embed/9-Jl0dxWQs8?si=-XzJJ3h4Dp4TqVD4" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

<div class="full-bleed-side">
<iframe width="560" height="315" loading="lazy" src="https://www.youtube.com/embed/D8GOeCFFby4?si=VW2DHR4JfSBNgYgx" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div> -->

#### 3.5.2 Storing Facts with FFN
<small class="secnav">[$\leftarrow$ §3.5.1](#351-dynamic-embeddings-with-attention) [$\uparrow$ Table of Contents](#33-learning-dynamic-representations-with-attention) [§3.5.2 $\rightarrow$](#352-embedding-we-and-unembedding-wu)</small>

<div class="dropcap">

Storing facts
consectetur adipiscing elit. Donec aliquam varius mi, pharetra scelerisque nulla vehicula ut. Cras ac faucibus dolor. Nunc tempus efficitur ultricies. Nullam non fermentum elit, et tincidunt ante. Donec hendrerit metus ac urna semper, in facilisis leo egestas. Integer sit amet quam ultrices, dapibus sem a, volutpat velit. Pellentesque eget ipsum consequat sem luctus blandit a et nibh. Mauris gravida felis ut dignissim volutpat. Quisque volutpat pulvinar enim in venenatis. Integer posuere tincidunt leo vel congue. Sed ex velit, posuere ut nibh nec, ultrices malesuada nibh. Fusce scelerisque mollis neque id fringilla. Etiam rhoncus quam a leo ultrices rutrum non vitae est. Donec bibendum, arcu sagittis consequat vestibulum, lectus elit bibendum libero, non rhoncus lorem lorem a neque. Sed ex felis, rutrum non consequat eget, tincidunt ac lacus.

</div>

<div class="full-bleed">
<iframe height="500px" loading="lazy" src="https://www.youtube.com/embed/9-Jl0dxWQs8?si=euBSxbH2NnVnPMdM" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>


```python
class FFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        D = config.n_embd
        self.c_fc = nn.Linear(D, 4*D) # projecting up to extract features from context embeddings
        self.gelu = nn.GELU(approximate='tanh') # (Hendrycks and Gimpel 2016 https://arxiv.org/abs/1606.08415)
        self.c_proj = nn.Linear(4*D, D) # projecting back down to residual pathway
        self.c_proj.GPT2_SCALE_INIT = 1

    def forward(self, X_BTD):
        X_BT4D = self.c_fc(X_BTD)
        X_BT4D = self.gelu(X_BT4D)
        X_BTD = self.c_proj(X_BT4D)
        return X_BTD
```

#### 3.5.2 Embedding $W_{E}$ and Unembedding $W_{U}$
<small class="secnav">[$\leftarrow$ §3.5.2](#352-storing-facts-with-ffn) [$\uparrow$ Table of Contents](#33-learning-dynamic-representations-with-attention) [§3.5.3 $\rightarrow$](#353-optimizing-loss-with-adamw-on-cross-entropy)</small>

#### 3.5.3 Optimizing Loss with AdamW on Cross Entropy
<small class="secnav">[$\leftarrow$ §3.5.2](#352-embedding-we-and-unembedding-wu) [$\uparrow$ Table of Contents](#33-learning-dynamic-representations-with-attention) <span></span></small>

<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

<div class="order-unit" data-chapter="4" data-track="systems"></div>

## 4. The Engine of Automatic Differentiation

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#table-of-contents) <span></span></small>

<div class="toc">

- [4. The Engine of Automatic Differentiation](#4-the-engine-of-automatic-differentiation)
  - [4.1 Automatic Differentiation with Backpropagation](#41-automatic-differentiation-with-backpropagation)
    - [4.1.1 Forward Mode with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.forward()`]()
    - [4.1.2 Backward Mode with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.backward()`]()
    - [4.1.3 Stochastic Gradient Descent with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.optim.sgd()`]()
    - [4.1.4 Adam with <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.optim.adamw()`]()
  - [4.2 Gradient-Based Optimization](#42-gradient-based-optimization)
    - [4.2.1 Representing Models with `Graph<`<img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor>`]()
    - [4.2.2 Implementing Forward Pass for <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn.Embedding()`]()
    - [4.2.3 Implementing Forward Pass for <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn.Linear()`]()
    - [4.2.4 Implementing Forward Pass for <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn.Tanh()`]()
  - [4.3 From Multi Core to Many Core Processors]()

</div>



<!-- <div class="dropcap">

The Age of Research, roughly spanning the time period of 2012-2019,
was a period which we've discovered, invented, and constructed for ourselves
throughout [Part I. Elements of Networks](#i-elements-of-networks) and [Part II. Neural Networks](#ii-neural-networks) which compose together into a unified coverage of both deep learning *architecture* and deep learning *systems*.
We have now built foundation in the art of tensor programs, specifically the tensor program of the transformer, which although is a single architecture variant, is extremely general across any domain which can be casted as autoregressive next-token prediction.
Although this is the final chapter where we evolve our implementation of <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht`](https://github.com/j4orz/borscht) from a numerical library to a full-blown bateries included deep learning framework like `torch`,
let us briefly recall our journey that led us to this very moment.

</div>

After [Chapter 1. Self-Supervised Sequence Learning with Single-Layer Networks](#1-self-supervised-sequence-learning-with-single-layer-networks) and [Chapter 3. Self-Supervised Pre-Training with Deep Networks](#3-self-supervised-sequence-learning-with-deep-networks),
we have now built foundation in the *architecture* of deep neural networks, which culminated in implementing the training and inference loops for `nanogpt` in [§3.5 Learning Representations with GPTs](#35-learning-representations-with-gpts).

First, we understand that language models such as [`nanogpt`](https://github.com/karpathy/nanogpt), [`Chat`](https://chatgpt.com/), and [`Claude`](https://claude.ai)
are *evaluated* as next-token predictors $f: V^{*} \to V$ which although *decide* on a final classifying token $\mathbf{y} \in V$ for the given context $(\mathbf{x}_1,\mathbf{x}_2,\dots,\mathbf{x}_t)\in V^{*}$ (todo $V^{t}$?), have a step of *inference* by modeling language *stochastically* with a conditional random variable $Y|X_1,X_2,\dots,X_N$ endowed with a probability distribution $p_{Y|X_1,X_2,\dots,X_N}(\mathbf{y}|\mathbf{x}_1,\mathbf{x}_2,\dots,\mathbf{x}_t)$ where such distribution corresponds to an array $\mathbf{y} \in \reals^{V}$
which can be represented by a <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://github.com/j4orz/borscht) with `.shape` of `(V)`.
This was the first step in our transition from classical software 1.0 to the jazz of software 2.0,
namely, by transitioning from *variables* to *random variables* in [§1.1 From Deterministic to Stochastic Logic](#11-from-deterministic-to-stochastic-logic).

Second, we understanding that such language models probabilistically specified as autoregressive next-token predictors $f$ are *implemented* by estimating the parameterization of their functions with weights $\mathbf{w}$ and bias $b$ so that $f_{\theta}$ where $\theta:= \{\mathbf{w}, b\}$ is a function that takes in a one-hot vector $\mathbf{x}$ as input (expand, context?), evaluates the weighted sum with $\mathbf{w}$ which is the standard inner product of the dot product, and then either uses the dot product directly in the case of linear regression with [§1.3 From Discrete to Dimensional Data](#13-from-discrete-to-dimensional-data)
or further composes the output with a squashing function $\sigma(\cdot)$
in [§1.4 Parameterizing Classification with Logistic Regression](#13-parameterizing-classification-with-linear-regression). In either case, both models $f$ are specified *dimensionally* with linear algebra and implemented with the *optimization* of differential calculus.

Third, we increased the expressivity of such *implementations* by transitioning from *localist representations* of one hot vectors to *distributional representations* of feature map $\phi(\mathbf{x})$. We started with a vanilla multi-layer perceptron also known as a feedforward neural net.

Fourth, we explored various inductive biases, exploring FFNs, CNNs, RNNs, culminating in GPTs
with their core attention mechanism.

Moreover, after [Chapter 2. The Parallelized Multidimensional Tensor](#2-the-massively-parallel-multidimensional-tensor),
we also have foundation in the *systems* of deep neural networks, which culminated in implementing the training and inference loops for `nanogpt` in [§3.5 Learning Representations with GPTs](#35-learning-representations-with-gpts).

First, layer -1
implemented our own <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">[`borscht.Tensor`](https://github.com/j4orz/borscht)
by [§2.1 Virtualizing Shapes with Strides](#21-virtualizing-shapes-with-strides)

and layer 0 [§2.2 Accelerating Basic Linear Algebra on CPUs](#22-accelerating-basic-linear-algebra-on-cpus). -->


**automatic differentiation**<span class="defnote">**automatic differentiation**</span>
**optimizers**<span class="defnote">**optimizers**</span>
**network primitives**<span class="defnote">**network primitives**</span>
**parallel programming**<span class="defnote">**parallel programming**</span>
**massively parallel processors**<span class="defnote">**massively parallel processors**</span>
**graphics processing unit (GPU)**<span class="defnote">**GPU**</span>
**CUDA Rust**<span class="defnote">**CUDA Rust**</span>
**PTX**<span class="defnote">**PTX**</span>
**SASS**<span class="defnote">**SASS**</span>

Finish strong young hacker.

### 4.1 Automatic Differentiation with Backpropagation <!-- borscht.forward(), borscht.backward() -->
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#table-of-contents) [§4.2 $\rightarrow$](#42-gradient-based-optimization)</small>

> In which we ...

<div class="toc">

- [4.1.1 Representing Models with `Graph<`<img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.Tensor>`]()
  - [4.1.1 Algorithmic Differentiation via Tape]()
  - [4.1.2 Algorithmic Differentiation Functionally]()
  - [4.1.3 Implementing Backward for FFN]()
  - [4.1.4 Implementing Backward for CNN]()
  - [4.1.5 Implementing Backward for RNN]()
  - [4.1.6 Implementing Backward for GPT]()

</div>

#### 4.1.1 Algorithmic Differentiation
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#41-automatic-differentiation-with-backpropagation) [§4.1.2 $\rightarrow$](#412-implementing-backward-for-ffn)</small>

<div class="dropcap">

Automatic Differentiation as opposed to symbolic or numeric differentiation can be considered an algorithmic implementation of differentiation on a computational graph.

</div>

<br><br><br>

#### 4.1.2 Implementing Backward for FFN
<small class="secnav">[$\leftarrow$ §4.1.1](#411-algorithmic-differentiation) [$\uparrow$ Table of Contents](#41-automatic-differentiation-with-backpropagation) [§4.1.5 $\rightarrow$](#415-implementing-backward-for-gpt)</small>

#### 4.1.5 Implementing Backward for GPT
<small class="secnav">[$\leftarrow$ §4.1.2](#412-implementing-backward-for-ffn) [$\uparrow$ Table of Contents](#41-automatic-differentiation-with-backpropagation) [§4.2 $\rightarrow$](#42-gradient-based-optimization)</small>


<!-- #### 4.2.2 Implementing Forward Pass for FFN

In which we implement the forward pass for `class MLP(nn.Module)`
with
<img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn.Embedding()`
<img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn.Linear()`
<img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht.nn.Tanh()`

<div class="full-bleed">

<img class="ffn_circuit" src="./assets/ffn_circuit.webp" alt="" style="display: block; margin: 0 auto">

</div>

{{#nb 4.1_makemore.ipynb:3 hl=14,17-20,32,37,43}} -->

### 4.2 Gradient-Based Optimization
<small class="secnav">[$\leftarrow$ §4.1](#41-automatic-differentiation-with-backpropagation) [$\uparrow$ Table of Contents](#table-of-contents) [§4.3 $\rightarrow$](#43-from-multi-core-to-many-core-processors)</small>

`Tensor.backward()` function in order to materialize the gradient of the loss on our
parameter weights $w = (W^{(0)}, \dots , W^{(l-1)})$ which gradient descent uses in it's update rule
$\theta^{t+1} \coloneqq \theta^{t} - \alpha\nabla\mathscr{L}(\theta)$.
We will now dive deeper into how `.backward()` is implemented. -->

#### 4.1.4 Stochastic Gradient Descent

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#42-gradient-based-optimization) [§4.1.5 $\rightarrow$](#415-adam)</small>

#### 4.1.5 Adam

<small class="secnav">[$\leftarrow$ §4.1.4](#414-stochastic-gradient-descent) [$\uparrow$ Table of Contents](#42-gradient-based-optimization) [§4.2.3 $\rightarrow$](#423-implementing-forward-pass-for-cnn)</small>


#### 4.2.3 Implementing Forward Pass for CNN

<small class="secnav">[$\leftarrow$ §4.1.5](#415-adam) [$\uparrow$ Table of Contents](#42-gradient-based-optimization) [§4.2.4 $\rightarrow$](#424-implementing-forward-pass-for-rnn)</small>

#### 4.2.4 Implementing Forward Pass for RNN

<small class="secnav">[$\leftarrow$ §4.2.3](#423-implementing-forward-pass-for-cnn) [$\uparrow$ Table of Contents](#42-gradient-based-optimization) [§4.2.5 $\rightarrow$](#425-implementing-forward-pass-for-gpt)</small>

#### 4.2.5 Implementing Forward Pass for GPT

<small class="secnav">[$\leftarrow$ §4.2.4](#424-implementing-forward-pass-for-rnn) [$\uparrow$ Table of Contents](#42-gradient-based-optimization) [§4.3 $\rightarrow$](#43-from-multi-core-to-many-core-processors)</small>

<div class="full-bleed">
  <img class="transformer" src="./assets/transformer.webp" alt="">
</div>

<div class="full-bleed">
<div class="dual">

{{#nb 4.1_makemore.ipynb:1 hl=1-2,11,24,26,28-29,45}}
{{#nb 4.1_makemore.ipynb:2 hl=6,8-11,29-33,35,48,62}}

</div>
</div>

### 4.3 From Multi Core to Many Core Processors
<small class="secnav">[$\leftarrow$ §4.2](#42-gradient-based-optimization) [$\uparrow$ Table of Contents](#table-of-contents) [§4.4 $\rightarrow$](#44-accelerating-attention)</small>


### 4.4 Accelerating Attention
<small class="secnav">[$\leftarrow$ §4.3](#43-from-multi-core-to-many-core-processors) [$\uparrow$ Table of Contents](#table-of-contents) <span></span></small>

<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

<div class="order-unit" data-chapter="5" data-track="architecture"></div>

## 5. Scaling Parrots to Assistants, Reasoners, and Agents

### 5.1 Pre-training Parrots with Large Language Models

> In which we

<div class="toc">

- [5.1 Pre-training Parrots with Large Language Models]()
    - [5.1.1 Scaling Laws]()
    - [5.1.2 Architecture with Mixture of Experts]()
    - [5.1.3 Approximate Second-Order Methods]() <!-- taylor approximate the loss. we want the second order term with the hessian -->
    - [5.1.4 Hyperparameters with $μ$P](#514-hyperparameters-with-up)

</div>

#### 5.1.1 Scaling Laws
<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#51-pre-training-parrots-with-large-language-models) [§5.1.2 $\rightarrow$](#512-architecture-with-mixture-of-experts)</small>


<div class="dropcap">

Era of scale, from the era of research

</div>

<div class="full-bleed">

<iframe loading="lazy" src="./assets/scaling_laws.html" title="scaling laws for neural language models" frameborder="0" style="aspect-ratio: 1200 / 395; max-width: 1150px; margin: 0 auto"></iframe>

</div>

<small>*Language modeling performance improves smoothly as model size, dataset size, and compute are scaled up in tandem, with a power-law relationship to each factor when not bottlenecked by the other two. Recreated from Figure 1 of [Kaplan et al. (2020)](https://arxiv.org/abs/2001.08361).*</small>

<div class="full-bleed">

<iframe loading="lazy" src="./assets/emergence.html" title="emergent abilities of large language models" frameborder="0" style="aspect-ratio: 1200 / 760; max-width: 1150px; margin: 0 auto"></iframe>

</div>

<small>*Eight examples of emergence in the few-shot prompting setting, where each point is a separate model. A task is emergent when performance stays at random until a certain scale, after which it rises well above random. Recreated from Figure 2 of [Wei et al. (2022b)](https://arxiv.org/abs/2206.07682).*</small>

#### 5.1.2 Architecture with Mixture of Experts
<small class="secnav">[$\leftarrow$ §5.1.1](#511-scaling-laws) [$\uparrow$ Table of Contents](#51-pre-training-parrots-with-large-language-models) [§5.1.3 $\rightarrow$](#513-optimizer-with-muon)</small>


#### 5.1.3 Optimizer with Muon
<small class="secnav">[$\leftarrow$ §5.1.2](#512-architecture-with-mixture-of-experts) [$\uparrow$ Table of Contents](#51-pre-training-parrots-with-large-language-models) [§5.1.4 $\rightarrow$](#514-hyperparameters-with-up)</small>

<div class="dropcap">

</div>

#### 5.1.4 Hyperparameters with $u$P
<small class="secnav">[$\leftarrow$ §5.1.3](#513-optimizer-with-muon) [$\uparrow$ Table of Contents](#51-pre-training-parrots-with-large-language-models) [§5.2 $\rightarrow$](#52-mid-training-assistants-with-reinforcement-learning-with-human-feedback)</small>

### 5.2 Mid-training Assistants with Reinforcement Learning with Human Feedback

### 5.3 Post-training Reasoners with Reinforcement Learning with Verifiable Rewards

<div class="full-bleed">

<iframe loading="lazy" src="./assets/cot_scaling.html" title="chain-of-thought prompting vs model scale" frameborder="0" style="display: block; width: 100%; max-width: 560px; aspect-ratio: 600 / 676; margin: 0 auto"></iframe>

</div>

<small>*Chain-of-thought prompting enables large language models to solve challenging math problems, and is an emergent ability of model scale. Recreated from Figure 4 of [Wei et al. (2022a)](https://arxiv.org/abs/2201.11903), with solve rates from its Table 2.*</small>

<div class="order-unit" data-intermezzo="two"></div>

<div class="order-unit" data-chapter="6" data-track="systems"></div>

## 6. Tensor Kernels, Compilers, and Runtimes

### 6.1 From CUDA Rust to CuteDSL

### 6.2 Accelerating Attention

<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [FlashAttention - Tri Dao | Stanford MLSys #67](https://www.youtube.com/watch?v=gMOAud7hZg4)*</span>

<span class="lecnote">*<span class="fa-svg"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><!--! Font Awesome Free 6.2.0 by @fontawesome - https://fontawesome.com License - https://fontawesome.com/license/free --><path d="M512 256c0 141.4-114.6 256-256 256S0 397.4 0 256S114.6 0 256 0S512 114.6 512 256zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9V344c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z"/></svg></span> [Flash Attention 2.0 with Tri Dao](https://www.youtube.com/watch?v=IoMSGuiwV3g)*</span>

### 6.3 From `sm80` (Ampere) to `sm90` (Hopper)

#### 6.3.1 Matrix Multiplication

<small class="secnav"><span></span> [$\uparrow$ Table of Contents](#63-from-sm80-ampere-to-sm90-hopper) [§6.3.2 $\rightarrow$](#632-attention)</small>

#### 6.3.2 Attention

<small class="secnav">[$\leftarrow$ §6.3.1](#631-matrix-multiplication) [$\uparrow$ Table of Contents](#63-from-sm80-ampere-to-sm90-hopper) [§6.4 $\rightarrow$](#64-from-sm90-hopper-to-sm100-blackwell)</small>

### 6.4 From `sm90` (Hopper) to `sm100` Blackwell

### 6.5 Tensor Compiler

### 6.6 Tensor Runtime
