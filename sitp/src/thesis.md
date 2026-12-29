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

The Intelligence Revolution is currently taking it's course, and when future generations of humanity look back
at the 21st century, they will ask: "why there weren't more people who successfully navigated this transition?".
This is no different to how some prospered during the Industrial Revolution, while others did not.
This led to a group of people taking advantage of the fear and resentment from the latter with the most atrocious economic philosophy ever to spread that called itself Communism. History doesn't repeat itself but it rhymes.
If you are technical enough to understand high school math — which surprisingly, is all you need to train artificial intelligence — then you have no excuse to not understand the most powerful technology of this century.

</div>

Everyone should know how to train a neural network, in the same way we educate ourselves with foundational literacy
in the sciences and humanities.
Heeding OpenAI's call for AI to maximize human empowerment<span class="sidenote-number"></span><span class="sidenote">*See [(Altman and Brockman 2026)](https://openai.com/index/people-must-remain-in-control-of-the-future/?utm_source=chatgpt.com) and [(OpenAI 2026)](https://openai.com/index/human-oversight-of-ai-research/).*</span>,
this textbook is a book with explanations, visualizations, and motivations hand-crafted for humans to stay in the loop, and understand the technology we call artificial intelligence.

The sample efficiency and compression of human intelligence is still *better*<span class="sidenote-number"></span><span class="sidenote">*For the sticklers, include evolution's pre-training in the comparison.*</span> than that of current artificial intelligence, and that this textbook will help you transition through this revolution better than using a large language model strictly by itself.
The number of prompts you would have to figure out are worth asking and then digesting
all of the textbook's content — which guides you from the mathematics of machine learning, to deep learning, and even deep learning systems — is, bluntly speaking, a lot.
This is the textbook I wish I had just two years ago.

First principles thinking becomes more crucial during times of change, crisis, and kairos.
Because knowledge is power (*scientia potentia est*), AI researchers are starting to make it harder to access.
For instance, in late 2026, we are seeing Anthropic lobotomizing model capabilities for AI research
and individuals such as Michael Nielson withdrawing their deep learning textbook — both under the name of safety<span class="sidenote-number"></span><span class="sidenote">*See [(McClandish 2026)](https://www.anthropic.com/news/expanding-safeguards-ai-research) and [(Nielson 2026)](https://neuralnetworksanddeeplearning.com/).*</span>, albeit on different sides of the coin.
The only normative claim this book makes is that individuals *should* understand how this technology works.

Whether those individuals end up making the next breakthrough in AI capability,<br>
whether they make the next breakthrough in AI safety,<br>
whether they help us find cheaper power for GPUs,<br>
whether they harnessing AI with human-centered creative design,<br>
or find the right policy for our countries,<br>
having knowledge of the underlying technology is necessary<br>
for the individual human (*magnifica humanitas*) in the 21st century.<br>

So take nobody's word for it (*nullius in verba*),
and build your own artificial intelligence running on your own deep learning framework, both from scratch.
Then, make your own conclusions yourself.

Godspeed.<br>

<details>
<summary>Click to read how I found myself writing this book. Otherwise, dive right in.</summary>

<div class="defnote defnote-embed"><blockquote class="twitter-tweet" data-conversation="none" data-width="300"><p lang="en" dir="ltr">1.5k lines of rust and 100 commits later, we can now inference the FFN neural language model from (Bengio et al. 2003) straight from Karpathy&#39;s Zero to Hero. all you have to do is replace the single &quot;import torch&quot; line with &quot;import picograd&quot; 😎</p>&mdash; j4orz (@j4orz) <a href="https://x.com/j4orz/status/1907452857248350421?ref_src=twsrc%5Etfw">April 2, 2025</a></blockquote></div>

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

<div class="defnote defnote-embed"><blockquote class="twitter-tweet"><p lang="en" dir="ltr">I mean, it&#39;s fun, just not necessary. <br><br>your book looks cool.</p>&mdash; Sasha Rush (@srush_nlp) <a href="https://x.com/srush_nlp/status/2115908992191099050?ref_src=twsrc%5Etfw">October 29, 2026</a></blockquote> <script async src="https://platform.x.com/widgets.js" charset="utf-8"></script></div>

The transition started with a tweet showcasing the beginnings of a tensor library evaluating the forward pass of a feed forward network
from Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) course.
While it was illuminating to start implementing each individual torch call that the nets from `makemore` were making,
my knowledge and foundation was quite fragmented as I personally never took any statistical machine learning course from college<span class="sidenote-number"></span><span class="sidenote">*Only remembering my amazing lecturer's in algebra and analysis [Professor. West](https://www.math.uwaterloo.ca/%7Ejjwest/OfficeHours.htm)'s [juggling](https://www.youtube.com/watch?v=sy4g2W6NU1M), and [Professor. Wolczuk](https://wolczuk.com/)'s [Ukrainian floor dancing](https://www.youtube.com/results?search_query=dan+wolczuk+dancing)*</span>,
and I wasn't sure how to bridge myself to industrial deep learning systems such as `tinygrad`<span class="sidenote-number"></span><span class="sidenote">*Here's a small PR I landed in tinygrad [making logsumexp numerically stable](https://github.com/tinygrad/tinygrad/pull/6921). It felt like I was contributing to <span class="smallcaps">LLVM</span> without having taken a course on compiler construction to learn the basics of parsing, optimization, and lowering.*</span>, `torch`, `jax`, `vllm`, and `sglang`.
In other words, I was a neural network script kiddie!

<div class="defnote defnote-embed"><blockquote class="twitter-tweet" data-conversation="none" data-width="300"><p lang="en" dir="ltr">We really could use a SICP for DL. We have the Little Lisper for DL (<a href="https://t.co/su31hFJeUe">https://t.co/su31hFJeUe</a>) but that&#39;s a different type of book entirely.</p>&mdash; Shriram Krishnamurthi (primary: Bluesky) (@ShriramKMurthi) <a href="https://x.com/ShriramKMurthi/status/2051049923617968353?ref_src=twsrc%5Etfw">May 3, 2026</a></blockquote></div>

Shortly after, I decided to take the plunge and started drinking from the firehose of deep learning canon
such as (Duda et al., 1973), (Wasserman 2004), (Mackay 2003), (Hastie et al. 2009), (Goodfellow et al. 2016), (Murphy 2022), and (Bishop and Bishop 2023).
The one thought I could not get out of my head was *where is the <span class="smallcaps">SICP</span> for software 2.0*?
Given how the acceleration of Scaling Laws and the slowing of Moore's Law created evolutionary pressure to turn our deep learning frameworks
into full-fledged systems with fusion compilers and inference engines all powered by tensor cores,
where is the book that can lead me through various layers of software 2.0 abstraction the same way <span class="smallcaps">SICP</span> led us all through software 1.0's substitution model, environment model, evaluator model, and translator + register model of compute?

While I found two excellent resources on building your own torch-like autograd by Tianqi Chen's 10-414 Carnegie Mellon and Alexander Rush's CS5781 at Cornell,
I personally would have enjoyed a more unified resource that took me from math, to deep learning, to deep learning systems in a *single unbroken sequence of exposition*,
and perhaps others would feel similarly. That is the genesis story for this book, whose north star (or stated more audaciously, central research question) is the following:<br>

**What does the SICP for deep learning look like**?<br>
In other words, what is one possible pedagogical basis for the convex hull of artificial intelligence?<br>

</details>

<details>
<summary>Click to read the behind the scenes cognitive science and education research driving the curriculum of the textbook. Otherwise, dive into the book!</summary>

<div class="defnote defnote-embed"><blockquote class="twitter-tweet"><p lang="en" dir="ltr">I would fail this interview question</p>&mdash; difficultyang (@difficultyang) <a href="https://x.com/difficultyang/status/1978662834813694202?ref_src=twsrc%5Etfw">October 16, 2025</a></blockquote> <script async src="https://platform.x.com/widgets.js" charset="utf-8"></script> We would fail as well. Perhaps the person who can pass will use the semantic chasm presented in SITP as their basis.</div>

<div class="dropcap">

First and foremost, while the *substance* of this book — the sheer breadth of the semantic chasm it bridges, namely from ngram models to tensor compilers — is heavily inspired by Harold Abelson, Gerald Sussman with Julie Sussman in <span class="smallcaps">SICP</span> — bridging the learner from evaluating arithmetic in Scheme to implementing a compiler for it — the *form* is heavily inspired by Shriram Krishnamurthi from his involvement in the [How to Design Programs](https://htdp.org/), [Data-Centric Introduction to Computing](https://dcic-world.org/), and [Programming Languages: Application and Interpretation](https://www.plai.org/) textbooks, who takes pedagogy as a teaching professor seriously.
While I wasn't going to publish any novel research nor contributions in the field of deep learning systems during this transitory period of my career, I decided that I was going to do this book "right"<span class="sidenote-number"></span><span class="sidenote">*Or at the very least, better than the [Typescript](https://www.youtube.com/@j4orz/playlists) and [Algorithm](https://github.com/4thd1m/iruka) tutorials I made during sophmore year.*</span><br><br> What does "right" look like?<br> In short and in spirit, it looks like treating curriculum design *as* a [research engineering problem](https://youtu.be/5c0BvOlR5gs?si=j1jqNb19mpfpCrXy).

</div>

**Goal**

The central problem and therefore goal of any pedagogical material in mathematics and science is that of **transfer** [(Bransford and Schwartz 1999)](https://aaalab.stanford.edu/assets/papers/earlier/Rethinking_transfer_a_simple_proposal_with_multiple_implications.pdf) — a declarative concept and procedural skill learned in one context is used successfully in another. While Shriram mentioned the concept of *function* and *gravity* as exemplars of transfer in mathematics and physics respectively, there is also a lot *transfer* to be done in the discipline of deep learning:

First, there is the mathematics needed *for* machine learning.<br>
Second, there is the machine learning needed *for* deep learning.<span class="sidenote-number"></span><span class="sidenote">*For instnace, not all machine learning methods in a text like [(Hastie et al., 2009)]() are relevant to the deep learning of today.*</span><br>
Third, there is the deep learning systems needed *for* deep neural language modeling.<span class="sidenote-number"></span><span class="sidenote">*We note that systems programming in the world of software 2.0 is less optional than it was in the world of software 1.0. That is, with the headwinds of Moore's Law [(Moore 1965)](https://hasler.ece.gatech.edu/Published_papers/Technology_overview/gordon_moore_1965_article.pdf) slowing down and the tailwinds of Scaling Laws [(Kaplan et al., 2020)](https://arxiv.org/pdf/2001.08361) showing up, researchers in artificial intelligence need to explore inductive biases that **scale** with compute [the Bitter Lesson (Sutton 2019)](www.incompleteideas.net/IncIdeas/BitterLesson.html).<br><br>
In practice, this means being able to accelerate their research — whether in architecture, or optimizers — on massively parallel hardware if not at the lowest levels with languages such as CuTeDSL, at least with a language at the tile-level of abstraction such as Triton and cutile. A good case study is Tri Dao's FlashAttention, enabling the training of transformer-based large language models consisting of quadratic asymptotic attention mechanisms *without* low rank or sparse approximations.*</span><br>

While these may seem artificially constructed to the expert (see the phenomena of *expert blind spot* [Nathan et al., 2001](https://website.education.wisc.edu/mnathan/Publications_files/2001_NathanEtAl_ICCS_EBS.pdf)), these are indeed *challenging* bridges to transfer across.

They would have to read three excellent textbooks and one course:<br>
For the first transfer, there exists [Mathematics for Machine Learning (Deisenroth et al., 2020)](https://mml-book.github.io/),<br>
for the second transfer, there exists [Speech and Language Processing (Jurafky and Martin 2026)](https://web.stanford.edu/~jurafsky/slp3/),<br>
for the third transfer, there exists [Programming Massively Parallel Processors (Hwu et al., 2026)]().<br>

Lastly, there is actually a fourth bridge of transfer that we have omitted.
Although this textbook refers to deep learning as "software 2.0" many times throughout the book,
it is very much unlike programming software 1.0 in that deep learning is an **experimental science**.
That is, rather than implement the pure math of accounting, commerce, social networks, "programmers" of software 2.0 must run **experiments**.

While there does indeed *exist* some traditional resources that try to nudge our discipline closer to that of the aspirationally named *computer science* — for instance, <span class="smallcaps">PLAI</span> is in fact one of them [(Krishnamurthi 2008)](https://cs.brown.edu/people/sk/Publications/Papers/Published/sk-teach-pl-post-linnaean/) with it's "Standard Model of Languages" [(Lu and Krishnamurthi 2024)](https://cs.brown.edu/people/sk/Publications/Papers/Published/lk-smol-tutor/) induced from a set of black-box mystery languages. Returning back to deep learning, this has motivated Kotha and Hashimoto's excellent [CS312: Deep Learning Alchemy](https://deep-learning-alchemy.github.io/) at Stanford.

<span class="smallcaps">SITP</span>'s **goal** is to supplant in a *fronting* fashion these three books and course with one. The learner I had in mind while writing the book was a freshman or sophmore college student applying for an internship in artificial intelligence, graduating the reade to the other resources at the end of each chapter (see the further reading), and the book overall (see the afterword).

**Method**

Now that we understand *what* the goal of the textbook is, *how* do we achieve such a goal?

1. Explicit Instruction
2. Deep Structural Similarity
3. Process for Performing Tasks

- although it's impossible to completely orthogonalize the graph of concepts into a linear format, i've tried my best to topologically sort it.
- one unifying thread of autoregressive language modeling intelligence -> energy toks/s flops/w

- The structure of the book, unifying thread of language modeling woven into the fabric of the text
is a shaped like an hourglass, similar to a (Jurafsky) or (Coterell)
- most of the bulk is in the first third (lots of conceptual math) and last third (lots of programming)
- claim: these are the declarative concepts and procedural skills a learner needs to succeed in deep learning
- the middle is the experimental approach which people can only learn through experimentation

structure
- Chapters 1 and 2 correspond are preliminary chapters.
  - Presenting the continuous mathematics for machine learning, treating mathematics as a programming language's standard library.
  - all unified using the multidimensional array data structure (Tensor).
  - probability is presented from an inference perspective from the get-go, following a similar approach of (Wasserman)
  - linear algebra is presented from a variational perspective from the get-go, following a similar approach of (Strang), or a modern numerical linear algebra textbook such as (Solomon) or (Darve)
  - differential calculus

- Chapter 3 and 4

- Chapter 5 and 6 correspond to scaling chapters

**Evaluation**


</details>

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
    if (!t.contains("coal") && !t.contains("navy") && !t.contains("ayu") && !t.contains("tibet")) return;
    document.querySelectorAll(".defnote-embed .twitter-tweet").forEach(function (q) {
      q.setAttribute("data-theme", "dark");
    });
  })();
</script>
<script async src="https://platform.x.com/widgets.js" charset="utf-8"></script>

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

