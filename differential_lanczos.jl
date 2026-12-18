using SymPy
using LinearAlgebra: Tridiagonal

"""
    differential_lanczos(φ₀, x, inner_product, steps::Integer)

Return the `steps + 1` symbolic basis functions `φ` and their square
tridiagonal differentiation matrix `D`.

`inner_product(f, g)` must be Hermitian, linear in `f`, and satisfy
`inner_product(diff(f, x), g) == -inner_product(f, diff(g, x))`.
The seed `φ₀` is normalised internally. Column `n` gives the coefficients of
`diff(φ[n], x)` in the basis `φ`, with the final derivative projected onto its
span. Normalisation requires provably positive, finite form values.
"""
function differential_lanczos(φ₀, x, inner_product, steps::Integer)
    steps >= 0 || throw(ArgumentError("steps must be nonnegative"))

    function form_norm(f, label)
        value = simplify(Sym(inner_product(f, f)))
        if value.is_positive !== true || value.is_finite !== true
            throw(ArgumentError("$label needs a finite, provably positive form value (got $value)"))
        end
        return sqrt(value)
    end

    φ₀ = Sym(φ₀)
    φ = Sym[simplify(φ₀ / form_norm(φ₀, "The seed"))]
    b = fill(Sym(0), steps)
    c = fill(Sym(0), steps + 1)

    for n in eachindex(c)
        dφ = diff(φ[n], x)
        c[n] = simplify(-im * Sym(inner_product(dφ, φ[n])))
        n == length(c) && break  # The final column only needs its diagonal coefficient.

        residual = dφ - im * c[n] * φ[n]
        if n > 1
            residual += b[n - 1] * φ[n - 1]
        end
        residual = simplify(residual)
        b[n] = form_norm(residual, "Residual at step $n")
        push!(φ, simplify(residual / b[n]))
    end

    D = Tridiagonal(b, im .* c, -b)
    return φ, D
end
