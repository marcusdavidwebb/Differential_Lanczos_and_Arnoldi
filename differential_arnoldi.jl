using SymPy

"""
    differential_arnoldi(φ₀, x, inner_product, steps::Integer)

Return the `steps + 1` symbolic basis functions `φ` and their square
upper Hessenberg differentiation matrix `D`.

`inner_product(f, g)` must be Hermitian and linear in `f`. The seed `φ₀` is
normalised internally. Column `n` gives the coefficients of `diff(φ[n], x)`
in the basis `φ`, with the final derivative projected onto its span.
Each normalisation requires a provably positive, finite form value.
"""
function differential_arnoldi(φ₀, x, inner_product, steps::Integer)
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
    D = zeros(Sym, steps + 1, steps + 1)

    for n in axes(D, 2)
        residual = diff(φ[n], x)
        for k in 1:n
            D[k, n] = simplify(Sym(inner_product(residual, φ[k])))
            residual = simplify(residual - D[k, n] * φ[k])
        end
        n == size(D, 2) && break  # The final derivative only needs its projection.

        D[n + 1, n] = form_norm(residual, "Residual at step $n")
        push!(φ, simplify(residual / D[n + 1, n]))
    end

    return φ, D
end
