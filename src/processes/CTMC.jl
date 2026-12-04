# ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
# Continuous Time Markov Chain (time-reversible with discrete state)
struct RateMatrix{M<:AbstractMatrix,S<:AbstractVector,E<:Eigen}
    Q::M
    scale::S
    spectrum::E
end

function RateMatrix(Q::AbstractMatrix, π::AbstractVector)
    scale = sqrt.(π)
    return RateMatrix(Q, scale, eigen(Symmetric(Diagonal(scale) * Q * Diagonal(inv.(scale)))))
end

transprobs(R::RateMatrix, t::Real, x₀::Integer) =
    R.scale .* (R.spectrum.vectors * (exp.(t .* R.spectrum.values) .* R.spectrum.vectors[x₀, :])) ./ R.scale[x₀]
transmat(R::RateMatrix, t::Real) =
    Diagonal(inv.(R.scale)) * R.spectrum.vectors * Diagonal(exp.(t .* R.spectrum.values)) * R.spectrum.vectors' * Diagonal(R.scale)

struct CTMC{D<:Categorical,R<:RateMatrix} <: AbstractProcess{D,Categorical}
    statdist::D
    rates::R
end

CTMC(statdist::Categorical, Q::AbstractMatrix) = CTMC(statdist, RateMatrix(Q, probs(statdist)))

function CTMC(π::AbstractVector{<:Real}, Q::AbstractMatrix{<:Real})
    n = length(π)
    size(Q) == (n, n) || throw(DimensionMismatch("Q must be $n x $n"))
    all(π .> 0) || throw(ArgumentError("stationary probabilities must be positive"))
    isapprox(sum(π), one(eltype(π)); atol=1e-10) || throw(ArgumentError("stationary probabilities must sum to one"))
    all(isapprox.(vec(sum(Q; dims=2)), 0; atol=1e-10)) || throw(ArgumentError("rows of Q must sum to zero"))
    all(Q[i, j] >= 0 for i in 1:n for j in 1:n if i != j) || throw(ArgumentError("off-diagonal entries of Q must be nonnegaive"))
    all(isapprox.(transpose(π) * Q, 0; atol=1e-10)) || throw(ArgumentError("π must be stationary for Q"))
    isapprox(Diagonal(π) * Q, transpose(Diagonal(π) * Q); atol=1e-10) || throw(ArgumentError("Q must be reversible with respect to π"))

    return CTMC(Categorical(π), Q)
end

function CTMC(Q::AbstractMatrix{<:Real})
    # compute statdist from eq: statdist * Q = 0 and 1ᵀπ=1
    # can replace last row of Q with 1's to capture both.
    n, m = size(Q)
    n == m || throw(DimensionMismatch("Q must be square"))

    A = copy(transpose(Q))
    b = zeros(eltype(Q), n)
    A[end, :] .= one(eltype(Q))
    b[end] = one(eltype(Q))
    π = A \ b
    return CTMC(π, Q)
end

# Create a matrix r[i, j] = ℙ[Xᵢ, Yⱼ | process p]
# which gives the joint probability of points Xᵢ and Yⱼ under process p
function jointlogpdf!(r::AbstractMatrix, c::CTMC, t::Real,
                      X::AbstractVecOrMat,
                      Y::AbstractVecOrMat)
    r .= jointlp(c, t)[vec(X), vec(Y)]
    return r
end

function statlogpdf!(r::AbstractVector{<:Real}, c::CTMC,
                     X::AbstractVecOrMat)
    r .= logpdf.(Ref(statdist(c)), vec(X))
    return r
end

generator(c::CTMC) = c.rates.Q
transmat(c::CTMC, t::Real) = transmat(c.rates, t)
transprobs(c::CTMC, t::Real, x₀::Integer) = transprobs(c.rates, t, x₀)

statdist(c::CTMC) = c.statdist

jointlp(c::CTMC, t::Real) = log.(transmat(c, t)) .+ reshape(log.(probs(statdist(c))), :, 1)

function transdist(c::CTMC, t::Real, x₀::Integer)
    probabilities = max.(transprobs(c, t, x₀), 0)
    return Categorical(probabilities ./ sum(probabilities))
end
transdist(c::CTMC, t::Real, x₀::AbstractArray) = transdist(c, t, only(x₀))

holding_probability(c::CTMC, t::Real, state::Integer) = exp(t * generator(c)[state, state])

num_states(c::CTMC) = size(generator(c), 1)


Base.show(io::IO, c::CTMC) = print(io, "CTMC(" *
                                  "\nnum states: " * string(num_states(c)) *
                                  "\nstat dist: " * string(round.(statdist(c).p; digits=3)) *
                                  "\nQ matrix: " * string(round.(generator(c); digits=3)) *
                                  "\n)")


# ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
# CTMC based substitution process

# given some rate matrix Q, we can find the transition matrix P(t)
# by exponentiating Q

# i.e. P(t) = exp(t * Q)

# p(i, j) = π(i) * P(t)[i, j]

# p(i, _) = π(i)

# so the substitution model should implement likelihood Methods
# for i -> j as well as equilibrium frequencies

# Q = S diag(Π) where S is symmetric exchangeability matrix,
#        Π is equilibrium frequencies

function substitution_process(S::LowerTriangular, Π::AbstractVector; r = 1.0)
    r > 0 || throw(ArgumentError("rate must be positive"))
    S = Matrix(Symmetric(S, :L))
    S[diagind(S)] .= 0.0

    Q = S * Diagonal(Π)
    Q[diagind(Q)] .= vec(sum(-Q, dims = 2))

    mean_replacement = -dot(Q[diagind(Q)], Π)
    mean_replacement > 0 || throw(ArgumentError("mean substitution rate must be positive"))

    Q ./= mean_replacement
    Q .*= r

    return CTMC(Π, Q)
end

const PAML_DIR = pkgdir(@__MODULE__, "data", "paml")

function read_paml(path)
    numbers = filter(!isnothing, tryparse.(Float64, split(read(path, String))))
    S = zeros(20, 20)
    for ((i, j), s) in zip([(i, j) for i in 2:20 for j in 1:i-1], numbers)
        S[i, j] = s
    end
    frequencies = numbers[191:210]
    return LowerTriangular(S), frequencies ./ sum(frequencies)
end

function substitution_process(model::Symbol; r=1.0, frequencies=nothing)
    S, model_frequencies = read_paml(joinpath(PAML_DIR, "$(lowercase(String(model))).dat"))
    return substitution_process(S, something(frequencies, model_frequencies); r)
end
