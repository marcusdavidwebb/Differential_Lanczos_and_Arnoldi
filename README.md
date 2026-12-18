# Differential Lanczos and Arnoldi algorithms

Julia code accompanying Arieh Iserles and Marcus Webb, [*T-systems: a theory of orthonormal functions with a tridiagonal differentiation matrix*](https://arxiv.org/abs/2603.11628v2).

Starting from a smooth seed $f$, the algorithms construct an orthonormal basis of the differential Krylov space $\operatorname{span}\{f,f',\ldots,f^{(N)}\}$ and the corresponding differentiation matrix. [Differential Lanczos](differential_lanczos.jl) (Algorithm 1) gives a skew-Hermitian tridiagonal matrix. [Differential Arnoldi](differential_arnoldi.jl) (Algorithm 2) allows more general Hermitian forms and gives an upper Hessenberg matrix.

## Installation

Run the following commands from the repository root. Use Julia 1.13.4 to reproduce the environment recorded in `Manifest.toml`. The first run requires an internet connection and may take several minutes.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(; allow_autoprecomp=false)'
julia --project=.
```

The examples were tested with SymPy.jl 2.3.4 and Python SymPy 1.14.0. The manifest fixes the Julia dependencies. Python packages are managed separately. With PyCall's default Conda configuration, `using SymPy` installs Python SymPy if necessary. If PyCall uses an existing Python installation, install `sympy==1.14.0` in that environment. In Julia, `using SymPy; println(sympy.__version__)` reports the Python SymPy version.

Either algorithm file can be included independently. Neither requires a graphics session.

## Example

With the usual $L^2(\mathbb R)$ inner product, a Gaussian seed gives the signed Hermite functions of §3.2.1.

```julia
using SymPy
include("differential_lanczos.jl")

@syms x::real
φ₀ = exp(-x^2 / 2)
inner_product(f, g) = integrate(simplify(f * conj(g)), (x, -oo, oo))

φ, D = differential_lanczos(φ₀, x, inner_product, 2)
Matrix(D)

include("differential_arnoldi.jl")
ψ, H = differential_arnoldi(φ₀, x, inner_product, 2)
@assert ψ == φ && H == Matrix(D)
```

Both algorithms give

$$
D=\begin{pmatrix}
0 & -1/\sqrt{2} & 0 \\
1/\sqrt{2} & 0 & -1 \\
0 & 1 & 0
\end{pmatrix}.
$$

## Conventions and assumptions

The arguments are a symbolic seed, a real symbolic variable, a function `inner_product(f, g)` and an integer `steps`. The form must be Hermitian, linear in its first argument and conjugate-linear in its second. The seed and its derivatives must belong to the domain of the form. An infinite sequence requires linearly independent derivatives.

For `steps = N`, the algorithms return `N + 1` functions and a square matrix of order `N + 1`. Julia's `φ[n+1]` represents $\varphi_n$, with $\varphi_0=f/\|f\|$. The entry `D[m+1,n+1]` is $\langle\varphi_n',\varphi_m\rangle$. The first $N$ columns give the full expansions of the derivatives. The last column represents the projection of $\varphi_N'$ onto the computed span. At zero steps only the normalised seed and this one projection coefficient are returned.

Lanczos requires $\langle f',g\rangle=-\langle f,g'\rangle$ on the differential Krylov spaces, including the appropriate boundary conditions. It returns a `Tridiagonal` matrix with the convention

$$
\varphi_n'=-b_{n-1}\varphi_{n-1}+\mathrm{i}c_n\varphi_n+b_n\varphi_{n+1},
\qquad b_{-1}=0,\quad b_n>0,\quad c_n=-\mathrm{i}\langle\varphi_n',\varphi_n\rangle.
$$

Arnoldi projects the derivative successively against all preceding functions and the current function. It requires no integration-by-parts identity. The Hamiltonian examples use

$$
\langle f,g\rangle_V=\int_{\mathbb R}\bigl(f'\overline{g'}+Vf\overline g\bigr)\,\mathrm{d}x.
$$

For both algorithms the form must be finite and strictly positive on the seed and each residual to be normalised. It may be indefinite on the ambient space. Both routines raise `ArgumentError` if SymPy cannot establish finiteness and positivity, including when a residual vanishes. Specify assumptions on parameters where needed, for example `@syms a::positive`. Negative integer steps raise `ArgumentError` and non-integer arguments raise `MethodError`.

## Reproducing the figures

The following command generates all two-dimensional figures using CairoMakie, including the six quartic H-system functions. It does not load GLMakie.

```sh
julia --project=. reproduce_figures.jl --2d
```

For all figures, including the four three-dimensional bar charts, run the following command in a graphics session with [OpenGL 3.3 or later](https://docs.makie.org/stable/explanations/backends/glmakie). GLMakie needs a working graphics context even though the script opens no plot windows.

```sh
julia --project=. reproduce_figures.jl
```

The script writes PDF and PNG files to `figures/` beside the script. The line plots are vector graphics in the PDFs. The bar charts are embedded raster images. Use `--charlier` to generate Figure 2.2 alone. An optional final argument selects an output directory, resolved relative to the working directory. The second command below illustrates a run from another directory.

```sh
julia --project=. reproduce_figures.jl --charlier my-figures
julia --project=/path/to/repo /path/to/repo/reproduce_figures.jl --2d my-figures
```

The numbering follows [arXiv v2](https://arxiv.org/abs/2603.11628v2). Figure 3.1 is a schematic.

| Figure | Calculation | Output files without extensions |
| --- | --- | --- |
| 2.1 | §2.4.2, four periodic functions for weights $2^{-\lvert k\rvert}$ | `Periodic0`–`Periodic3`, `PeriodicFunctions` |
| 2.2 | §2.4.3, four periodic functions for the symmetric weights below, $a=1/2$ | `Charlier0`–`Charlier3`, `CharlierFunctions` |
| 2.3 | §§2.5 and 3.2.4, six functions from $\exp(-1/(1-x^2))$ on $(-1,1)$ | `Ess0`–`Ess5`, `EssFunctions` |
| 3.2, left | §3.2.3, $b_0,\ldots,b_{10}$ for the periodic seed proportional to $3/(5-4\cos x)$ | `Period` |
| 3.2, right | §3.2.4, $b_0,\ldots,b_{10}$ for the seed of Figure 2.3 | `Ess` |
| 4.1 | §4.4, six H-system functions for $V(x)=x^4$ | `quarticHsystem` |
| 4.2 | §4.5, entrywise moduli of the transposed $17\times17$ sections for $e^{-x^2}$, $x^4$, $1+x+x^2$ and $x^4-2x$, in that order | `Bar1`–`Bar4`, `HamiltonianMatrices` |

The periodic examples in §2.4 use $\mathrm{d}x/(2\pi)$ on $[-\pi,\pi]$ and Fourier modes $e^{\mathrm{i}kx}$. Section 3.2.3 uses $\mathrm{d}x$, giving normalised spectral masses $(3/5)4^{-|k|}$. The Hamiltonian examples start from $\exp(-x^2/2)$ and normalise it separately for each potential.

Version 2 corrects the normalisation and signs in Figure 2.1 and the double counting of the constant Fourier mode in Figure 2.2. Figure 3.2 combines the two coefficient plots from [arXiv v1](https://arxiv.org/abs/2603.11628v1).

Figure 2.2 uses a single symmetric measure on $\mathbb Z$ derived from the Charlier weights,

$$
\rho_k=\frac{a^{|k|}}{|k|!\,(2e^a-1)}.
$$

The atom at zero occurs once. These weights give one irreducible tridiagonal matrix and real functions of alternating parity. The one-sided Charlier polynomials are orthogonal for a different measure. Adjoining their unshifted reflection would duplicate the constant Fourier mode.

## Computational details

The implementations are intended for small symbolic calculations. Differentiation, simplification and integration can become expensive after only a few steps. In finite precision, errors in the inner products can cause loss of orthogonality. The algorithms do not check the boundary conditions or reorthogonalise the basis.

[The figure script](reproduce_figures.jl) supplies the same algorithms with inner products computed from Gram matrices. For Lanczos it uses a formal seed and its derivatives. The geometric moments are exact. For Figure 2.2 the infinite-series moments are evaluated to 60 decimal digits and only the final Fourier sums are truncated, at $|k|=40$. For the endpoint example, QuadGK uses 256-bit arithmetic and a relative tolerance of $10^{-25}$ for the squared derivative norms. The Hamiltonian calculations use Gaussian moments evaluated to 60 decimal digits. Plot samples are converted to `Float64`.

As numerical checks, the final coefficients in Figure 3.2 are $b_{10}\approx12.3388540772$ (left) and $b_{10}\approx360.816755727$ (right). In the quartic example $D_{1,0}=\sqrt{21/10}$ and $D_{0,1}=3/\sqrt{210}$ in the paper's zero-based indexing.
