# julia --project=. reproduce_figures.jl [--2d | --charlier] [output_directory]
# Only the three-dimensional bar charts require GLMakie.
using SymPy, CairoMakie, QuadGK
include(joinpath(@__DIR__, "differential_lanczos.jl"))
include(joinpath(@__DIR__, "differential_arnoldi.jl"))

# Turn a small Gram matrix into the Hermitian form expected by either algorithm.
# Coefficient extraction is cached because the same basis functions recur.
function gram_inner_product(coefficients, G)
    cache = Dict{Sym, Vector{Sym}}()
    coeff(f) = get!(() -> coefficients(f), cache, f)
    return function inner(f, g)
        a, b = coeff(f), coeff(g)
        return sum(a .* (G[eachindex(a), eachindex(b)] * conj.(b)))
    end
end

# For a real even seed with vanishing boundary terms, q[m+1] = ||seed^(m)||²
# determines every derivative inner product by integration by parts.
# Keep the seed formal during Lanczos to avoid huge rational/trigonometric
# expressions. C[n+1,k+1] is the coefficient of seed^(k) in phi_n.
function lanczos_from_derivative_norms(x, q)
    steps = length(q) - 1
    φ₀ = sympy.Function("F", real = true)(x)
    # F^(steps+1) occurs only in the last diagonal pairing. Its parity is
    # opposite to the final basis function's, so its contribution is zero.
    derivatives = [diff(φ₀, x, k) for k in 0:steps]
    coefficients(f) = Sym[expand(f).coeff(d) for d in derivatives]
    G = [
        iseven(i + j) ? (-1)^abs((i - j) ÷ 2) * Sym(q[(i + j) ÷ 2 + 1]) : Sym(0)
            for i in 0:steps, j in 0:steps
    ]
    φ, D = differential_lanczos(φ₀, x, gram_inner_product(coefficients, G), steps)
    C = permutedims(hcat(coefficients.(φ)...))
    return C, D
end

# Applying z*d/dz twice advances sum(k^(2m)*z^k, k=1:infinity) to its next even moment.
function geometric_derivative_norms(a, steps)
    a = Sym(a)
    z = symbols("z")
    power_sum = z / (1 - z)
    q = Sym[1]
    for _ in 1:steps
        power_sum = sympy.cancel(z * diff(z * diff(power_sum, z), z))
        push!(q, 2 * (1 - a) / (1 + a) * subs(power_sum, z => a))
    end
    return q
end

# Symmetric measure derived from the Charlier weights, with zero counted once:
# rho[k] = a^abs(k)/(abs(k)! * (2exp(a)-1)), k in Z.
# Its real even Fourier seed is sqrt(rho[0]) + 2sum(sqrt(rho[k])*cos(k*x), k>=1).
function charlier_samples(grid; cutoff = 40)
    x, t = symbols("x t", real = true)
    a = Sym(1) / 2
    poisson_mgf = exp(a * (exp(t) - 1))
    q = vcat(
        Sym[1], [
            2 * subs(diff(poisson_mgf, t, 2m), t => 0) / (2 - exp(-a)) for m in 1:3
        ]
    )
    # Use exact infinite-series moments, evaluated at 60 digits to keep radicals small.
    C, D = lanczos_from_derivative_norms(x, sympy.N.(q, 60))
    amplitudes = [
        sqrt(0.5^k / Float64(factorial(big(k))) / (2exp(0.5) - 1)) for k in 0:cutoff
    ]
    # Only the final Fourier evaluation is truncated; cutoff=40 is ample at a=1/2.
    derivatives = [
        (m == 0 ? amplitudes[1] : 0.0) + 2 * (-1)^cld(m, 2) * sum(
            k^m * amplitudes[k + 1] * (iseven(m) ? cos(k * s) : sin(k * s))
                for k in 1:cutoff
        ) for m in 0:3, s in grid
    ]
    return Float64.(C) * derivatives, D
end

# Integral of x^k * exp(-a*x²) over the real line.
gaussian_moment(k, a = 1) = k < 0 || isodd(k) ? Sym(0) :
    factorial(big(k)) * sqrt(Sym(pi) / a) / (Sym(4a)^(k ÷ 2) * factorial(big(k ÷ 2)))

function hamiltonian_inner_product(x, φ₀, V, steps)
    # f=p*φ₀, g=q*φ₀. Integration by parts gives
    # <f,g>_V = integral((p' conj(q') + (V+1-x²)p conj(q))*exp(-x²)).
    # Sixty-digit moments avoid large exact radicals at order 17.
    potential_moment = if V == exp(-x^2)
        k -> gaussian_moment(k, 2)
    else
        v = reverse(Sym.(sympy.Poly(V, x).all_coeffs()))
        k -> sum(v[j] * gaussian_moment(k + j - 1) for j in eachindex(v))
    end
    # Differentiating the final basis function raises its polynomial degree by one.
    degrees = 0:(steps + 1)
    G = [
        sympy.N(
            i * j * gaussian_moment(i + j - 2) + gaussian_moment(i + j) -
                gaussian_moment(i + j + 2) + potential_moment(i + j), 60
        )
            for i in degrees, j in degrees
    ]
    coefficients(f) = reverse(Sym.(sympy.Poly(expand(f / φ₀), x).all_coeffs()))
    return gram_inner_product(coefficients, G)
end

function derivative_samples(C, derivatives, grid; zero_endpoints = false)
    # Evaluate before converting to Float64: endpoint cancellation needs BigFloat.
    values = [
        zero_endpoints && abs(t) == 1 ? BigFloat(0) : f(BigFloat(t))
            for f in derivatives, t in grid
    ]
    result = Float64.(map(c -> N(c.evalf(70)), C) * values)
    all(isfinite, result) || error("Nonfinite basis samples")
    return result
end

function save_figure(fig, output_dir, name; backend = CairoMakie)
    save(joinpath(output_dir, name * ".png"), fig; backend, px_per_unit = 2)
    if backend !== CairoMakie
        # Embed the GL render in the PDF; Cairo never re-renders the 3D geometry.
        pixels = colorbuffer(fig; backend, px_per_unit = 2)
        w, h = size(fig.scene)
        fig = Scene(size = (w, h), camera = campixel!)
        image!(fig, (0, w), (0, h), rotr90(pixels))
    end
    save(joinpath(output_dir, name * ".pdf"), fig; backend = CairoMakie)
    return println("  Saved ", name)
end

# At two Makie units per TeX point, 16-unit labels print at 8 pt (\footnotesize).
paper_figure(width, height) = Figure(size = (2width, 2height), figure_padding = 8)

function basis_panels(output_dir, prefix, grid, values; ylims = (nothing, nothing), title = "")
    combined = Figure(size = (1000, 650))
    isempty(title) || Label(combined[0, :], title; fontsize = 22)
    columns = size(values, 1) ÷ 2
    for n in axes(values, 1)
        single = columns == 3 ? paper_figure(120, 109) : paper_figure(160, 120)
        row, col = fldmod(n - 1, columns)
        for position in (single[1, 1], combined[row + 1, col + 1])
            ax = Axis(
                position; title = "n = $(n - 1)", xlabel = "x", ylabel = "φₙ(x)",
                xticks = prefix == "Ess" ? (-1:1) : (-2:2:2),
                limits = (first(grid), last(grid), ylims...)
            )
            lines!(ax, grid, values[n, :]; color = Cycled(n))
        end
        save_figure(single, output_dir, "$(prefix)$(n - 1)")
    end
    return save_figure(combined, output_dir, prefix * "Functions")
end

function reproduce_charlier(output_dir = joinpath(@__DIR__, "figures"))
    mkpath(output_dir)
    CairoMakie.activate!()
    set_theme!(fontsize = 16, Lines = (linewidth = 2,))
    grid = range(-pi, pi; length = 1001)
    values, D = charlier_samples(grid)
    basis_panels(
        output_dir, "Charlier", grid, values;
        title = "Symmetric weights derived from the Charlier measure, a = 1/2"
    )
    return (; grid, values, D)
end

function coefficient_plot(output_dir, name, D)
    b = Float64.(D.dl)
    fig = paper_figure(180, 130)
    ax = Axis(fig[1, 1]; xlabel = "n", ylabel = "bₙ", xticks = 0:(length(b) - 1))
    scatterlines!(ax, 0:(length(b) - 1), b; linewidth = 2, markersize = 9)
    save_figure(fig, output_dir, name)
    return b
end

# Native cuboids retain the paper's solid bars and flat zero-entry tiles.
function matrix_bars!(position, A, title)
    rows, cols = size(A)
    ax = Axis3(
        position; title, xlabel = "row", ylabel = "column", zlabel = "|Dᵀ|",
        limits = (-0.5, rows - 0.5, -0.5, cols - 0.5, 0, 3.2),
        xticks = 0:4:(rows - 1), yticks = 0:4:(cols - 1), zticks = 1:3,
        protrusions = (24, 72, 54, 34),
        azimuth = -0.3pi, elevation = pi / 6, aspect = (1, 1, 0.8), perspectiveness = 0
    )
    boxes = [
        Rect3f(row - 1.4, col - 1.4, 0, 0.8, 0.8, A[row, col])
            for row in 1:rows, col in 1:cols
    ]
    poly!(
        ax, vec(boxes); color = repeat(resample_cmap(:viridis, cols); inner = rows),
        strokecolor = :gray25, strokewidth = 0.5
    )
    return ax
end

function reproduce_figures(output_dir = joinpath(@__DIR__, "figures"); bar_backend = nothing)
    mkpath(output_dir)
    CairoMakie.activate!()
    set_theme!(fontsize = 16, Lines = (linewidth = 2,))
    x = symbols("x", real = true)

    println("Periodic Lanczos examples")
    C, _ = lanczos_from_derivative_norms(x, geometric_derivative_norms(1 // 2, 3))
    # This seed has unit norm for (1/(2π))*integral(f*conj(g), -π, π).
    seed = sqrt(Sym(6)) / 3 / (3sqrt(Sym(2)) - 4cos(x))
    derivatives = [lambdify(diff(seed, x, n), [x]) for n in 0:3]
    grid = range(-pi, pi; length = 1001)
    basis_panels(output_dir, "Periodic", grid, derivative_samples(C, derivatives, grid))
    _, periodic_D = lanczos_from_derivative_norms(x, geometric_derivative_norms(1 // 4, 11))
    periodic_b = coefficient_plot(output_dir, "Period", periodic_D)

    println("Symmetric weights derived from the Charlier measure")
    reproduce_charlier(output_dir)

    println("Endpoint-singularity Lanczos example (256-bit quadrature)")
    endpoint_b = setprecision(BigFloat, 256) do
        seed = exp(-1 / (1 - x^2))
        derivatives = [lambdify(factor(diff(seed, x, n)), [x]) for n in 0:11]
        q = [
            first(
                quadgk(
                    t -> abs2(f(t)), BigFloat(-1), BigFloat(0), BigFloat(1);
                    rtol = big"1e-25"
                )
            ) for f in derivatives
        ]
        C, D = lanczos_from_derivative_norms(x, q)
        grid = range(-1, 1; length = 2001)
        values = derivative_samples(C[1:6, :], derivatives, grid; zero_endpoints = true)
        limit = 1.05maximum(abs, values)
        basis_panels(output_dir, "Ess", grid, values; ylims = (-limit, limit))
        coefficient_plot(output_dir, "Ess", D)
    end

    println("Hamiltonian Arnoldi examples")
    bars = !isnothing(bar_backend)
    steps = bars ? 16 : 5
    φ₀ = exp(-x^2 / 2)
    potentials = [exp(-x^2), x^4, 1 + x + x^2, x^4 - 2x]
    titles = ["V(x) = exp(−x²)", "V(x) = x⁴", "V(x) = 1 + x + x²", "V(x) = x⁴ − 2x"]
    combined = bars ? Figure(size = (1400, 1100)) : nothing
    matrices = Matrix{Float64}[]
    for (k, V) in enumerate(potentials)
        !bars && k != 2 && continue
        println("  ", titles[k])
        inner_product = hamiltonian_inner_product(x, φ₀, V, steps)
        φ, D = differential_arnoldi(φ₀, x, inner_product, steps)
        if bars
            A = permutedims(abs.(Float64.(D)))
            push!(matrices, A)
            fig = paper_figure(184, 175)
            matrix_bars!(fig[1, 1], A, titles[k])
            row, col = fldmod(k - 1, 2)
            matrix_bars!(combined[row + 1, col + 1], A, titles[k])
            save_figure(fig, output_dir, "Bar$k"; backend = bar_backend)
        end
        if k == 2
            grid = range(-4, 4; length = 801)
            fig = paper_figure(260, 165)
            ax = Axis(
                fig[1, 1];
                title = "H-system basis functions: V(x) = x⁴", xlabel = "x",
                ylabel = "φₙ(x)"
            )
            for n in 0:5
                f = lambdify(φ[n + 1], [x])
                lines!(ax, grid, Float64.(f.(grid)); label = "φ$n")
            end
            Legend(fig[1, 2], ax)
            save_figure(fig, output_dir, "quarticHsystem")
        end
    end
    bars && save_figure(combined, output_dir, "HamiltonianMatrices"; backend = bar_backend)
    println("Figures written to ", abspath(output_dir))
    return (; periodic_b, endpoint_b, matrices)
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode = !isempty(ARGS) && first(ARGS) in ("--2d", "--charlier") ? first(ARGS) : ""
    args = isempty(mode) ? ARGS : ARGS[2:end]
    if length(args) > 1 || any(arg -> startswith(arg, "--"), args)
        error("Usage: julia --project=. reproduce_figures.jl [--2d | --charlier] [output_directory]")
    end
    output_dir = isempty(args) ? joinpath(@__DIR__, "figures") : only(args)
    if mode == "--charlier"
        reproduce_charlier(output_dir)
    elseif mode == "--2d"
        reproduce_figures(output_dir)
    else
        import GLMakie
        reproduce_figures(output_dir; bar_backend = GLMakie)
    end
end
