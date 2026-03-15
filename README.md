# applekoe

applekoe is a Rust audio DSP engine for Apple Silicon.

It converts recursive filter cascades into fused block transforms and executes them with Apple native compute backends. The current production path is **Accelerate**, while **AMX** is kept as an experimental backend for deeper hardware exploration.

## Highlights

- Rust core DSP engine
- Whole-cascade fused block transform pipeline
- Accelerate powered high-performance execution
- Experimental AMX backend
- C ABI for integration with Apple native code
- macOS AUv3 shell and host app skeleton


## Architecture
![Applekoe Architecture](./picture/applekoe_architecture.svg)

## Mathematical Model

applekoe starts from a normalized second-order IIR section in transposed direct form II. For one biquad with input $x_n$, output $y_n$, and state $s_n = [z_{1,n}, z_{2,n}]^\top$,

$$
y_n = b_0 x_n + z_{1,n},
$$

$$
z_{1,n+1} = z_{2,n} + (b_1 - a_1 b_0)x_n - a_1 z_{1,n},
$$

$$
z_{2,n+1} = (b_2 - a_2 b_0)x_n - a_2 z_{1,n}.
$$

This gives a linear state-space model

$$
s_{n+1} = A s_n + B x_n, \qquad y_n = C s_n + D x_n,
$$

with

$$
A =
\begin{bmatrix}
-a_1 & 1 \\
-a_2 & 0
\end{bmatrix},
\qquad
B =
\begin{bmatrix}
b_1 - a_1 b_0 \\
b_2 - a_2 b_0
\end{bmatrix},
\qquad
C =
\begin{bmatrix}
1 & 0
\end{bmatrix},
\qquad
D = b_0.
$$

For a block of length $B$, define

$$
X =
\begin{bmatrix}
x_0 \\ x_1 \\ \vdots \\ x_{B-1}
\end{bmatrix},
\qquad
Y =
\begin{bmatrix}
y_0 \\ y_1 \\ \vdots \\ y_{B-1}
\end{bmatrix}.
$$

Unrolling the recurrence over the whole block yields the block-lifted form

$$
Y = T_x X + T_s s_0,
\qquad
s_B = U_x X + U_s s_0,
$$

where

$$
(T_x)_{ij} =
\begin{cases}
D, & i=j, \\
C A^{i-1-j} B, & i>j, \\
0, & i<j,
\end{cases}
\qquad
(T_s)_i = C A^i,
$$

$$
U_x =
\begin{bmatrix}
A^{B-1}B & A^{B-2}B & \cdots & B
\end{bmatrix},
\qquad
U_s = A^B.
$$

Thus one biquad block can be written as a single augmented linear operator,

$$
\begin{bmatrix}
Y \\
s_B
\end{bmatrix}
=
\underbrace{
\begin{bmatrix}
T_x & T_s \\
U_x & U_s
\end{bmatrix}
}_{F_{\mathrm{biquad}}}
\begin{bmatrix}
X \\
s_0
\end{bmatrix}.
$$

For a cascade with $M$ biquad sections, the total state is

$$
S \in \mathbb{R}^{2M},
$$

and the whole cascade is fused into one block operator

$$
\begin{bmatrix}
Y \\
S'
\end{bmatrix}
=
F_{\mathrm{cascade}}
\begin{bmatrix}
X \\
S
\end{bmatrix},
\qquad
F_{\mathrm{cascade}} \in \mathbb{R}^{(B+2M)\times(B+2M)}.
$$

Operationally, this means applekoe does not execute the cascade as stage-by-stage sample recursion. Instead, for fixed coefficients and a fixed block size, it precomputes $F_{\mathrm{cascade}}$, packs the current block input and state into $[X; S]$, performs one large matrix computation, and unpacks the result into the output block $Y$ and next state $S'$.

For batched processing across channels, voices, or instances, multiple columns are processed together:

$$
\begin{bmatrix}
Y^{(1)} & Y^{(2)} & \cdots
\end{bmatrix},
\qquad
\begin{bmatrix}
X^{(1)} & X^{(2)} & \cdots
\end{bmatrix},
$$

so the same fused operator is applied to many lanes at once. This is the mathematical reason why applekoe can map recursive DSP onto high-throughput matrix backends such as Accelerate, while keeping AMX as an experimental hardware-specific path.

## Processing Model

applekoe does not treat a filter cascade as a sequence of small per-stage runtime kernels.

Instead, for a fixed cascade configuration, it builds a single fused block-level transform of the form

$$
\begin{bmatrix}
Y \\
S'
\end{bmatrix}
=
F_{\mathrm{cascade}}
\begin{bmatrix}
X \\
S
\end{bmatrix}.
$$

Where:

- `X` is the current audio block
- `S` is the current cascade state
- `Y` is the output block
- `S'` is the next state
- `F_cascade` is the fused cascade transform

This lets Apple native matrix backends operate on a much larger and more favorable problem shape than a traditional per-sample recursive implementation.

## Backend Strategy

### Production backend

- **Accelerate**
- Best current backend for fused cascade execution on Apple Silicon
- Recommended default for real use

### Experimental backend

- **AMX**
- Custom low-level path for hardware exploration
- Not the default production backend

### Reference backend

- **Scalar recursive**
- Correctness baseline and fallback path

