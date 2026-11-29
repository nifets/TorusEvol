struct LabelledCategorical{T,C<:Categorical} <: DiscreteDistribution{Univariate}
    labels::Vector{T}
    categorical::C
end

LabelledCategorical(labels::AbstractVector, probabilities::AbstractVector{<:Real}) =
    LabelledCategorical(collect(labels), Categorical(probabilities))

Distributions.support(d::LabelledCategorical) = d.labels
Distributions.probs(d::LabelledCategorical) = probs(d.categorical)
Distributions.pdf(d::LabelledCategorical, x) = sum(p for (label, p) in zip(d.labels, probs(d)) if label == x; init=0.0)
Distributions.logpdf(d::LabelledCategorical, x) = log(pdf(d, x))

Base.rand(rng::AbstractRNG, d::LabelledCategorical) = d.labels[rand(rng, d.categorical)]
Base.rand(rng::AbstractRNG, d::LabelledCategorical, n::Int) = [rand(rng, d) for _ in 1:n]

domain(d::LabelledCategorical) = d.labels
