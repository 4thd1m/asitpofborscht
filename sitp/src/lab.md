# Labs

## Lab 1: Elements of Tensors

## Lab 2:

## Lab 3: Tensor++ and Matrix Decompositions

Extend `borscht.Tensor` with natively accelerated code

- Extend `Tensor` which we developed in [Chapter 2.1 Virtualizing Shapes with Strides](./book.md#21-virtualizing-shapes-with-strides), [Chapter 2.2 Accelerating Basic Linear Algebra on CPUs](./book.md#22-accelerating-basic-linear-algebra-on-cpus) with native implementations of the operations from Lab 1
- Extend `borscht.linalg.solve()` which we developed in [Chapter 2.3 From Performance Primitives to Linear Solvers](./book.md#23-from-performance-primitives-to-linear-solvers) with matrix decompositions

## Lab 4: Accelerating Matmul with Tiles and Layouts

Extend `borscht.Tensor` with cutedsl, and triton

- Extend `Tensor.__matmul__` which we developed in [Chapter 2.4 Accelerating Matrix Multiplication on GPUs](./book.md#24-accelerating-matrix-multiplication-on-gpus) with an alternatively accelerated matrix multiplication using cuteDSL

<!-- ## Lab 5

## Lab 6: Vision Language Action Model

## Lab 7: Custom Autograd Backwards for VLA

- Extend `Tensor.backward()` which we developed in [Chapter 4.1 Automatic Differentiation with Backpropagation](./book.md#41-automatic-differentiation-with-backpropagation) with accelerated VLA operations from Lab 6 -->