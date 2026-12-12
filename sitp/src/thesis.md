# Course Thesis

![](./assets/pref.webp)
<small>*Presenting an early outline of <span class="smallcaps">SITP</span> at [Toronto School of Foundation Modeling Season 1 (2025)](https://tsfm.ca/schedule)*</small>

## The Structure and Interpretation of The AI Curriculum

<div class="epigraph">

In the days when Sussman was a novice Minsky once came to him as he sat hacking at the PDP-6.<br><br>
"What are you doing?", asked Minsky.<br>
"I am training a randomly wired neural net to play Tic-Tac-Toe."<br>
"Why is the net wired randomly?", asked Minsky.<br>
"I do not want it to have any preconceptions of how to play"<br>
Minsky shut his eyes,<br>
"Why do you close your eyes?", Sussman asked his teacher.<br>
"So that the room will be empty."<br>
At that momment, Sussman was enlightened<br>

<span class="epigraph-source">*Sussman attains enlightenment*</span>

</div>

<!-- todo
- curriculum. nanochat. muon optimizer. muon kernels.
- progressive closure, knuth's deliberate lying. -->


<div class="dropcap">

This book is aspirationally titled [*The Structure and Interpretation of Tensor Programs*](./front.md), (<span class="smallcaps">SITP</span>)
as it's goal is to serve a similar role for software 2.0 as
[The Structure and Interpretation of Computer Programs](https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/6515/sicp.zip/full-text/book/book.html)
(<span class="smallcaps">SICP</span>) did for software 1.0.
Written by Harold Abelson and Gerald Sussman with Julie Sussman, <span class="smallcaps">SICP</span> took learners on a whimsical whirlwind tour throughout the essence of computation
starting with the elements of programs with functional programming, higher order functions, data abstraction, streams,
and ending with programming their own programming languages with virtual interpreters and register machine-based compiler.
Although perhaps somewhat more inconspicuous, there also exists [The Structure and Interpretation of Classical Mechanics](https://groups.csail.mit.edu/mac/users/gjs/6946/sicm-html/book.html) <span class="smallcaps">(SICM)</span> (Sussman and Wisdom 2001) and [Functional Differential Geometry](https://library.oapen.org/handle/20.500.12657/26057) <span class="smallcaps">(FDG)</span> (Sussman and Wisdom 2013) which cover classical and quantum mechanics of physics respectively.
We imagine that the next text would perhaps cover not statistical mechanics, but rather statistical machine learning,
building off the already introduced Tensor in <span class="smallcaps">FDM</span>.
We thus present [The Structure and Interpretation of Tensor Programs](./front.md) (<span class="smallcaps">SITP</span>).

</div>

<div class="defnote defnote-embed"><blockquote class="twitter-tweet" data-conversation="none" data-width="300"><p lang="en" dir="ltr">1.5k lines of rust and 100 commits later, we can now inference the FFN neural language model from (Bengio et al. 2003) straight from Karpathy&#39;s Zero to Hero. all you have to do is replace the single &quot;import torch&quot; line with &quot;import picograd&quot; 😎</p>&mdash; j4orz (@j4orz) <a href="https://x.com/j4orz/status/1907452857248350421?ref_src=twsrc%5Etfw">April 2, 2025</a></blockquote></div>

My alma matter was amongst those which took the <span class="smallcaps">SICP</span> approach, and as intended,
for someone coming into first year college have taken some elementary computer science courses from high school, it blew my mind (Lambda Calculus!).
After graduating college in 2022, I followed my curiosity for diving deeper into the souls of our machine by going on to developing industrial languages and
runtimes.<span class="sidenote-number"></span><span class="sidenote">*"There is only one project, architecture, operating system and languages, compiler, it's only one project. It's all together." -- Boris Babayan*</span>.
Particularly, I hacked on languages and runtimes with [domain specific cloud compilers](https://www.infoq.com/presentations/deploy-pipelines-coinbase/) and [cloud provisioners with decomissioners](https://www.infoq.com/presentations/coinbase-terraform-earth/) respectively.
At the end of 2022 though, when <span class="smallcaps">ChatGPT</span> was released by OpenAI my mind was blown and sniped twice more.
As someone programming since high school, I couldn't believe it at all!
The machines started speaking back to us in *our* own natural language!?
After two more years of hacking on cloud languages and runtimes, I started my transition from
domain specific cloud compilers from <span class="smallcaps">GPS</span> to <span class="smallcaps">TERRAFORM</span> to domain specific tensor compilers from <span class="smallcaps">TORCH</span> to <span class="smallcaps">TRITON</span>.<span class="sidenote-number"></span><span class="sidenote">*It turns out there is effectively zero overlap except that they are both compilers in that they take some source program and produce some target program.*</span>

The transition started with a tweet showcasing the beginnings of a tensor library evaluating the forward pass of a feed forward network
from Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) course.
While it was illuminating to start implementing each individual torch call that the nets from `makemore` were making,
my knowledge and foundation was quite fragmented as I personally never took any statistical machine learning course from college<span class="sidenote-number"></span><span class="sidenote">*Only remembering my amazing lecturer's in algebra and analysis [Professor. West](https://www.math.uwaterloo.ca/%7Ejjwest/OfficeHours.htm)'s [juggling](https://www.youtube.com/watch?v=sy4g2W6NU1M), and [Professor. Wolczuk](https://wolczuk.com/)'s [Ukrainian floor dancing](https://www.youtube.com/results?search_query=dan+wolczuk+dancing)*</span>,
and I wasn't sure how to bridge myself to industrial deep learning systems like `tinygrad`<span class="sidenote-number"></span><span class="sidenote">*Here's a PR I was able to land in tinygrad [making logsumexp numerically stable](https://github.com/tinygrad/tinygrad/pull/6921). It felt like I was contributing to <span class="smallcaps">LLVM</span> without having taken a course on compiler construction to learn the basics of parsing, optimization, and lowering.*</span>, `torch`, `jax`, `vllm`, and `sglang`.

<div class="defnote defnote-embed"><blockquote class="twitter-tweet"><p lang="en" dir="ltr">I mean, it&#39;s fun, just not necessary. <br><br>your book looks cool.</p>&mdash; Sasha Rush (@srush_nlp) <a href="https://x.com/srush_nlp/status/2115908992191099050?ref_src=twsrc%5Etfw">October 29, 2026</a></blockquote> <script async src="https://platform.x.com/widgets.js" charset="utf-8"></script></div>

Shortly after, I decided to take the plunge and started drinking from the firehose of deep learning canon
such as (Duda et al., 1973), (Wasserman 2004), (Mackay 2003), (Hastie et al. 2001) , (Goodfellow et al. 2015), and (Bishop and Bishop 2023).
The one thought I could not get out of my head was *where is the <span class="smallcaps">SICP</span> for software 2.0*?
Given how the Bitter Lesson and Scaling Laws created evolutionary to turn our deep learning frameworks
into full-fledged systems with fusion compilers and inference engines all powered by tensor cores,
where is the book that can lead me through various layers of software 2.0 abstraction the same way SICP led us all through software 1.0's substitution model, environment model, evaluator model, dand translator + register model of compute?

While I found two excellent resources on building your own torch-like autograd by Tianqi Chen's 10-414 Carnegie Mellon and Alexander Rush's CS5781 at Cornell,
I personally would have enjoyed a more unified resource that took me from math, to deep learning, to deep learning systems in a *single unbroken sequence of thought*,
and perhaps others would feel similarly. That is the genesis story for this book, whose north star (or stated more audaciously, central research question) is the following: **What does the SICP for deep learning look like**?
In other words, what is one possible pedagogical basis for the convex hull of artificial intelligence?


<div class="defnote defnote-embed"><blockquote class="twitter-tweet" data-conversation="none" data-width="300"><p lang="en" dir="ltr">We really could use a SICP for DL. We have the Little Lisper for DL (<a href="https://t.co/su31hFJeUe">https://t.co/su31hFJeUe</a>) but that&#39;s a different type of book entirely.</p>&mdash; Shriram Krishnamurthi (primary: Bluesky) (@ShriramKMurthi) <a href="https://x.com/ShriramKMurthi/status/2051049923617968353?ref_src=twsrc%5Etfw">May 3, 2026</a></blockquote></div>

Pur shortly, <span class="smallcaps">SITP</span>, is a function that maps learners from the product type of
an introductory computer science book such as [<span class="smallcaps">DCIC</span> (Fisler et al. 2025)](https://dcic-world.org/) and an introductory systems programming book like [<span class="smallcaps">TRPL</span> (Klabnik et al. 2015), (Crichton et al. 2022)](https://doc.rust-lang.org/book/)
to a frontier model report of [The Llama 3 Herd of Models (Meta 2024)](https://arxiv.org/abs/2407.21783) and frontier systems book like Hugging Face's [Ultra Scale Book (Tazi et al. 2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook).

$$
\begin{aligned}
\text{SITP}&: \href{https://dcic-world.org/}{\text{DCIC}} \times \href{https://rust-book.cs.brown.edu/}{\text{TRPL}} \to \href{https://arxiv.org/pdf/2407.21783}{\text{LLAMA3}} \times \href{https://huggingface.co/spaces/nanotron/ultrascale-playbook}{\text{USPB}} \\
\text{SITP} &:= \href{https://htdp.org/}{\text{HTDP}}(\href{https://web.stanford.edu/~jurafsky/slp3/}{\text{SLP}}, \href{https://www.bishopbook.com/}{\text{DL}}, \href{http://incompleteideas.net/book/the-book-2nd.html}{\text{RL}}, \href{https://epubs.siam.org/doi/book/10.1137/1.9781611972078}{\text{TAODCP}}, \href{https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1}{\text{PMPP}}, \href{https://www.stat.uchicago.edu/~lekheng/courses/309/books/Trefethen-Bau.pdf}{\text{NLA}}, \href{https://www.math.kent.edu/~reichel/courses/optimization/Numerical_Optimization.pdf}{\text{NO}})
\end{aligned}
$$

where the function $\text{HTDP}(\cdot)$ is the systematic and principled design of a curriculum implemented by chimera-like professors and lecturers whom are usually interested and capable in the intersection of both programming language theory (PLT) and computer science education (CSE). 
In the same way that we use non-intersective adjectives in the distinctions of fake gun vs gun, non-tight language model vs language model, there is also the teaching professor vs professor<span class="sidenote-number"></span><span class="sidenote">*"I think of the position as having “twice” the teaching and “half” the research as an assistant professor (of course individual approaches can and do differ!)." -- [@JoePolitz, September 5, 2024](https://x.com/JoePolitz/status/1831797256871375332)*</span>.
That is, <span class="smallcaps">SITP</span> applies the form of <span class="smallcaps">HTDP</span> developed by such teaching professors to the substance of deep learning. What then, is such a form?

<div class="dual">

```python
class MLP(nn.Module):
  def __init__(self):
    self.e = nn.Embedding()
    self.foo = nn.Sequential(
      nn.Linear()
      nn.Tanh()
      nn.Linear()
    )

model = MLP()
model.backward()
```

```python
class Transformer(nn.Module):
  def __init__(self):

model = Transformer()
model.backward()
```

</div>

Although there are specific tactics and design choices which I'll outline below, in short it's people who **care** that others **learn**. In short, empathy.<span class="sidenote-number"></span><span class="sidenote">*They also tend to enjoy programming with Lisp, Scheme, and Racket. Mileage may vary.*</span>
This is no different from the __mechanical empathy__ performance engineers have for every cycle and nanosecond of their kernels take. Nor is it different from the __taste__ artificial intelligence researcher have for every label and dataset in the corpus that is fed to their neural nets.

all text was human written: https://paulgraham.com/writes.html
many tikz diagrams and javascript animations were ai generated

3Blue1Brown's Series on Entropy, Linear Algebra, Calculus, and Neural Networks

CS109 -> CS229 -> CS224N -> CS234 -> CS336 -> CS312 -> CS329Z

GPU MODE


<!-- The [How to Design Programs](https://htdp.org/) <span class="smallcaps">HTDP</span> text  <span class="sidenote-number"></span><span class="sidenote">*This was the actual text used at my alma matter. Thank you to [Professor Ragde](https://cs.uwaterloo.ca/~plragde/flaneries/) for bringing it over, and to [Professor Vasiga](https://cs.uwaterloo.ca/~tmjvasig/) for bringing it to life.*</span> was also seminal in that it was the first computer science text to treat curriculum design *as* scientific research and an engineering problem [(Felleisen et al. 2004)](https://cs.brown.edu/people/sk/Publications/Papers/Published/fffk-htdp-vs-sicp-journal/), building *off* the shoulders of the giant that <span class="smallcaps">SICP</span> (Abelson and Sussman 1996) is.

>  First, the book discusses explicitly how programs should be constructed. Second, to tame the complexity of programming, it defines a series of teaching languages based on Scheme that represent five distinct knowledge levels through which students pass during their first course. The levels correspond to the complexity of data definitions that the program design guidelines use. Third, the book uses exercises to reinforce the explicit guidelines on program design; few, if any, exercises are designed for the sake of domain knowledge. Finally, the book uses more accessible forms of domain knowledge than <span class="smallcaps">SICP</span>. Because of this shift in emphasis, we gave our book the title How to Design Programs (<span class="smallcaps">HTDP</span>). -->

<!-- *the concreteness fading [(Fyfe et al. 2014)](https://eric.ed.gov/?id=EJ1036777) of declarative concepts in mathematics [(Hestenes et al. 1992)](https://gwern.net/doc/science/physics/1992-hestenes.pdf)* by presenting  notions just in time by defining them by their context, and iteratively refining (progressive disclosure) such concepts from the informal to formal ending in HtDP-style Intermezzos<span class="sidenote-number"></span><span class="sidenote">*Which present the formal syntax and semantics of a language.*</span>.

that *transfer [(Bransford and Schwartz 1999)](https://journals.sagepub.com/doi/abs/10.3102/0091732x024001061) to procedural skills of computation* [(Price et al. 2021)](https://www.lifescied.org/doi/pdf/10.1187/cbe.20-12-0276) in the context of deep learning. Such transfer is possible because the computational discipline of deep learning has lots of structural similarity with mathematics, and is why we have books such as [Deisenroth et al. (2020)](https://mml-book.github.io/), and subsequent courses follwing such book.

<iframe height="400px" width="100%" loading="lazy" src="https://www.youtube.com/embed/5c0BvOlR5gs?si=WpT3iVQbpjMMB6Ku"  title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

When it comes to the discipline of deep learning, there are two large jumps of *transfer* a learner must make.
The first one is that a learner must learn the mathematics *for* machine learning, while although elementary, has a non-trivial breadth of probability theory, linear algebra, differential calculus, and if the learner has the time,
to deepen such concepts with information theory, measure theory, and analysis.
One of the primary texts that seeks to provide a unified treatment in such mathematics *for* machine learning
is [(Deisenroth et al. 2020)](https://mml-book.github.io/)<span class="sidenote-number"></span><span class="sidenote">*"For instance, [Princeton's](https://www.cs.princeton.edu/courses/archive/spring21/cos302/) [COS302](https://www.youtube.com/playlist?list=PLCO4cUaBLHFEHo42HVIVWaSOvbAiH30uc) offered by Ryan Adams, which turns out to be the lab that created created [HIPS/autograd](https://github.com/hips/autograd) (led by Matthew Johnson, Dougal Maclaurin, and David Duvenaud), which inspired PyTorch! See [https://soumith.ch/blog/2023-12-17-pytorch-design-origins.md.html#/origins](https://soumith.ch/blog/2023-12-17-pytorch-design-origins.md.html#/origins)*</span>., which provides an excellent two part structure
with the foundational mathematics, followed by the applied.
The core motivation is that any gaps in mathematics can be filled, preparing a learner for a text like
such [(Goodfellow et al. 2016)](https://www.deeplearningbook.org/) to deepen their understanding in neural network architecture.

More recently, with the advent of scaling large language models [(Kaplan et al. 2020)](https://arxiv.org/pdf/2001.08361)
and the slowing of Moore's Law [(Moore 1965)](http://cva.stanford.edu/classes/cs99s/papers/moore-crammingmorecomponents.pdf),
another jump of *transfer* the learner must make is how to efficiently map their architecture and optimizers to massively parallel hardware at the level of a single graphics processing unit (<span class="smallcaps">GPU</span>) and multi <span class="smallcaps">GPU</span>.
The two canonical texts for this are [(Hwu et al. 2022)](https://www.educate.elsevier.com/book/details/9780323912310) for systems, and more recently
[(Tazi et al. 2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook)<span class="sidenote-number"></span><span class="sidenote">*"Alternatively, JAX Scaling Book (link.)*</span>.

As someone opening up PMPP, it was extremely frustrating to read the appendix that briefly covered the process of deep learning
without a proper foundation in the modeling of architecture and optimizers.

When I realized the two large jumps I was making from re-learning foundational mathematics to frontier architecture,
and from modeling frontier architecture to accelerating frontier architecture, my "aha" moment was realizing
the vast bridges a learner was being asked to cross, and realizing Shriram's taste of finding some intermediary point
to smoothen such a progression. This was the motivation for the explicit Design Recipe in HtDP to go from
blank page to a well-designed program, and more recently, property-based testing to go from unit tests to model checking and SAT solvers.
To return to the short description, SITP that maps learners from the product type of
an introductory computer science book and an introductory systems programming book
to a frontier model report such as the frontier technical report and frontier systems book.
That is,

$$\text{SITP}: \href{https://dcic-world.org/}{\text{DCIC}} \times \href{https://rust-book.cs.brown.edu/}{\text{TRPL}} \to \href{https://arxiv.org/pdf/2407.21783}{\text{LLAMA3}} \times \href{https://huggingface.co/spaces/nanotron/ultrascale-playbook}{\text{USPB}}$$

unity/intertwined mathematics and programming
- Evaluation (Benchmarks): Stochastics of probability theory $(\Omega, \mathcal{F}, \mathbb{P})$
- Specification (Architecture): Dimensionality of linear algebra $(V, \langle\cdot, \cdot\rangle)$
- Implementation (Optimizers): Approximation of differential calculus $\frac{d\mathscr{L}}{dw}$, $\nabla\mathscr{L}$, $\mathbb{J}$, $\mathbb{H}$
- Computation (Systems): Rooflines of processors $\text{max}(compute, communication)$


For instance, the traditional ordering one might approach to the discipline of deep learning is to *synthetically deduce* definitions starting from what is considered to be elementary (i.e your choice of foundations which you pay lip service to as a working mathematician: ZFC or DTT). The benefits of this approach is that the *transfer [(Bransford and Schwartz 1999)](https://journals.sagepub.com/doi/abs/10.3102/0091732x024001061)* of concepts is maximized — afterall, studying mathematics is simply generic programming. While this is no doubt the standard for most mathematical texts, this is what was special about the textbook How to Design Programs, an explicitly curriculum designed and engineered for transfer [(Felleisen et al. 2004)](https://cs.brown.edu/people/sk/Publications/Papers/Published/fffk-htdp-vs-sicp-journal/) expositing programming based off the principles of set theory (whatever that may mean).

all in the context of autoregressive language modeling, culminating in the transformers architecture -->

<!-- during a crisis, it's the Kairos (καιρός). the opportune moment.
we are living in the eye of the storm, and it's hard to predict what comes next.

- one case study: Shampoo/Muon, Muon Kernels (Tri Dao), CuTe Layout
- check afterword. check repo singsys for
  - gpt2 -> dsv3 -> k3
  - hopper, blackwell, rubin, feynman
- this book is a take on such a normative claim.
- not only does SITP cover AI, it uses AI
- https://www.coreauto.com/blog/when-ai-starts-writing-systems-code mlsys 2026 keynote

foo

- primary goal: understanding. but after understanding, automate yourself.
- in some sense, the intelligence revolution is simply an extension of the information revolution, not only in the information theoretical sense where next-token predicion can be viewed as compression, but also in the practical sense where we all first learned Python to automate something.
- everyone must start becoming research engineers. instantiate new patterns of bits or atoms into reality.
  - perhaps thats the next transformer with continual learning (core auto)
  - perhaps thats the next transformer with memory (engram)
  - perhaps thats the next theory of deep learning (learning mechanics)
  - perhaps thats the next deep learning framework (modula)
  - perhaps thats the next gpu (matx)
  - perhaps thats the next human assistant (thinking)
  - perhaps thats the next scientific assistant (periodic labs, isomorphic labs)
  - perhaps thats the next imaging (midjourney, art and medical)
  - perhaps thats the next digital physical (pragmatic)
  - perhaps thats the next education (eureka)
  - perhaps thats the next god with SSI
  - or perhaps it's curing cancer, or getting to mars
  - these are prompts that are not 1 shot -->

<script>
  // Stamp the card dark before widgets.js renders it: the widget reads
  // data-theme once, at render time, so a stylesheet cannot reach inside the
  // iframe afterwards. mdBook has already put its theme class on <html> by the
  // time this runs (see the head script in theme/index.hbs), and this script is
  // synchronous while widgets.js is async, so the attribute is always in place
  // first. Switching themes without a reload leaves the card as it was rendered.
  // Keep this block below the LAST embed on the page: it only sees the
  // blockquotes the parser has already reached.
  (function () {
    var t = document.documentElement.classList;
    if (!t.contains("coal") && !t.contains("navy") && !t.contains("ayu")) return;
    document.querySelectorAll(".defnote-embed .twitter-tweet").forEach(function (q) {
      q.setAttribute("data-theme", "dark");
    });
  })();
</script>
<script async src="https://platform.x.com/widgets.js" charset="utf-8"></script>






<!--

- the what (math) the how (computation) are equally important,
  moore's law, hardware software codesign, researchers writing kernels
  chapter 1 and 3 seem quite different than chapters 2 and 4, but they are really unified in this era of deep learning systems
  for research engineers, chapters 2 and 4 might be "the how", but they are really "the what" because performance matters.
- position paper by [Krishnamurthi and Fisler (2020)](https://cs.brown.edu/people/sk/Publications/Papers/Published/kf-data-centric/) which has been operationalized at the school-level with [Bootstrap:Data Science](https://www.bootstrapworld.org/materials/data-science/) and at the collegiate-level with [Data Centric Introduction to Computing](https://dcic-world.org/)
- explicit instruction, and a process for performing procedural skills
- The difference between design and research seems to be a question of new versus good. Design doesn't have to be new, but it has to be good. Research doesn't have to be good, but it has to be new.
- problem of exposition (3B1B quote)
- https://www.paulgraham.com/desres.html

- https://docs.divio.com/documentation-system/, there are lots of tutorials and how to guides,
some explanations. not many references. at the limit, this is my attempt at creating a canonical reference.
  - https://docs.python.org/3/ and https://docs.astral.sh/uv/guides/
  - https://doc.rust-lang.org/stable/
  - https://lean-lang.org/learn/


- torch and vllm is the linux of AI, where is the xv6?
- curriculum engineering, drscheme (racket): https://cs.brown.edu/people/sk/Publications/Papers/Published/fffkf-drscheme-journal/, pyret: https://pyret.org/pyret-code/
- the book's breadth is ambitious but we should expect ourselves to learn more with AI now. AI is the rocketship for our minds.
- alan kay, lisp's interpreter is like maxwells equations, everyone should also implement back propagation and a mingpt https://karpathy.github.io/2026/02/12/microgpt/, ./assets/lisp.webp
- mark sarofim, golden age of systems,
linear algebra, numpy, and torch stood the test of time
- the only misnomer is that this is a book about torch, not jax
- use MIT and Standford because they are the standard when it comes to open course ware. i.e some MIT speedrunning Scott Young.
- lot of conceptual baggage
- karpathy as sensei. it's memey but it's the same as calling aristotle the first teacher.
this is why SITP heavily uses LLM101n
-->

Jeffrey Zhang<br>
Waterloo, Ontario<br>
August 2027<br>

## Acknowledgements

Cloud-V a community platform, an initiative of 10xEngineers for providing access to RVV1.0 compliant RISC-V development boards.
Lambda Labs for providing compute credits and access to NVIDIA GPUs.













<!-- (i.e Why another deep learning book?)

**Learning Outcomes (Tasks)**
learning probes, observable, signals, channels for feedback
interactive learning
-> no longer producing code (hieroglyphics)

[concept inventory (Hestenes et al. 1992)](https://gwern.net/doc/science/physics/1992-hestenes.pdf)

Software 2.0, following [(Krishnamurthi and Fisler 2020)](https://cs.brown.edu/people/sk/Publications/Papers/Published/kf-data-centric/)

- Lectures
- Readings (with concreteness fading following [(Fyfe et al. 2014)](https://eric.ed.gov/?id=EJ1036777)) (with interactive quizzes following [(Crichton and Krishnamurthi 2024)](https://willcrichton.net/#ck:profiling-learning)) with SITP
  - Declarative concepts
    - property based testing
    - tradeoff between x and y
    - system design/system invariants
- Labs (with Agentic Coding following [(Fisler et al. 2026)](https://cs.brown.edu/people/sk/Publications/Papers/Published/fkl-teach-nov-agentic-ai-era/))
  - Procedural skills
    - write a good design doc/test suite
    - code review
- centered around the Teaching Array Programming Language <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;
">[`borscht.Tensor`]() with language levels following the form of [(Felleisen et al. 2004)](https://cs.brown.edu/people/sk/Publications/Papers/Published/fffk-htdp-vs-sicp-journal/paper.pdf) but with the substance of <span class="smallcaps">NETSOR</span> and <span class="smallcaps">NETSOR$\top$</span> from [(Yang 2019)](https://arxiv.org/pdf/1910.12478) and [(Yang 2020)](https://arxiv.org/abs/2006.14548) as well as PTX, CUDA, CuTeDSL, Cutile.

Future Directions
- integrate a trimmed version of such curricula with highschool mathematics, following [(Felleisen and Krishnamurthi 2009)](https://cs.brown.edu/people/sk/Publications/Papers/Published/fk-why-cs-doesnt-matter/) and [Guzdial](https://computinged.wordpress.com/2019/10/04/computing-education-research-issues-in-task-specific-programming-precalculus-tsp-part-5-of-5/)
- collect profile data to suggest pedagogic interventions to imporove learner outcomes
- actually encapsulate language levels like racket-like `#lang` with julia metaprogramming
- map out the semantic space of language features with a Standard Model of APLs following [(Krishnamurthi 2008)](https://dl.acm.org/doi/pdf/10.1145/1480828.1480846) -->

