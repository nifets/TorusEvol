struct OrnsteinUhlenbeck{V,S,M,C} <: AbstractProcess{MvNormal, MvNormal}
    μ::V
    Σ::S
    A::M
    statcov::C
end

function OrnsteinUhlenbeck(μ::AbstractVector{<:Real}, Σ::AbstractMatrix{<:Real}, A::AbstractMatrix{<:Real})
    d = length(μ)
    size(Σ) == (d, d) || throw(DimensionMismatch("Σ must be $d x $d"))
    size(A) == (d, d) || throw(DimensionMismatch("A must be $d x $d"))
    Σpd = PDMat(Symmetric(Σ))
    return OrnsteinUhlenbeck(μ, Σpd, A, stationary_covariance(A, Σpd))
end

Base.length(p::OrnsteinUhlenbeck) = length(p.μ)
Statistics.mean(p::OrnsteinUhlenbeck) = p.μ

statdist(p::OrnsteinUhlenbeck) = MvNormal(p.μ, p.statcov)
drift(p::OrnsteinUhlenbeck, x::AbstractVector{<:Real}) = p.A * (p.μ .- x)

function transdist(p::OrnsteinUhlenbeck, t::Real, x₀::AbstractVector{<:Real})
    B = drift_coefficient(p.A, t)
    return MvNormal(p.μ .+ B * (x₀ .- p.μ), transition_covariance(B, p.statcov))
end

OrnsteinUhlenbeck(μ::AbstractVector{<:Real}, variance::Real, rate::Real) =
    OrnsteinUhlenbeck(μ, ScalMat(length(μ), 2*rate*variance), rate*I, ScalMat(length(μ), variance))

const IsotropicOU = OrnsteinUhlenbeck{<:Any, <:ScalMat, <:UniformScaling}

drift_coefficient(A::UniformScaling, t::Real) = exp(-t * A.λ) * I

transition_covariance(B::UniformScaling, C::ScalMat) = ScalMat(C.dim, C.value * (1-B.λ^2))

domain(d::MvNormal) = GaussianDomain(d)

marginal(d::MvNormal, dims::AbstractVector{Int}) = MvNormal(mean(d)[dims], cov(d)[dims, dims])

function Distributions.logpdf(d::MvNormal, x::AbstractVector{Union{Missing,T}}, ::Marginalise) where {T<:Real}
    observed = findall(!ismissing, x)
    return isempty(observed) ? 0.0 : logpdf(marginal(d, observed), T[x[i] for i in observed])
end

function Distributions.logpdf(d::StarDistribution{<:IsotropicOU}, descendants::AbstractVector)
    p = d.process
    decays = exp.(-p.A.λ .* d.ts)
    var = p.statcov.value
    cov = var .* (decays * decays')
    cov[diagind(cov)] .= var
    joint = MvNormal(PDMat(Symmetric(cov)))
    return sum(logpdf(joint, getindex.(descendants, i) .- p.μ[i]) for i in eachindex(p.μ))
end

function ancestral_posterior(d::StarDistribution{<:IsotropicOU}, descendants::AbstractVector)
    p = d.process
    decays = exp.(-p.A.λ .* d.ts)
    var = p.statcov.value
    precisions = decays .^ 2 ./ (var .* (1 .- decays .^ 2))
    precision = 1 / var + sum(precisions)
    shift = sum(λ / b .* (y .- p.μ) for (λ, b, y) in zip(precisions, decays, descendants))
    return MvNormal(p.μ .+ shift ./ precision, ScalMat(length(p), 1 / precision))
end
