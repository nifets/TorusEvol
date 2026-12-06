@testmodule TorusHelpers begin
    using TorusEvol, Test, Distributions, LogExpFunctions

    export torus_statistics, test_periodic, test_concentrates, accurate_logpdf

    torus_statistics(d) = let dim = length(d)
        [[x -> f(x[i]) for i in 1:dim for f in (cos, sin)];
         [x -> f(x[i] - x[j]) for i in 1:dim for j in i+1:dim for f in (cos, sin)]]
    end

    function test_periodic(d; n=10)
        for x in eachcol(rand(d, n))
            k = rand(-2:2, length(d))
            @test logpdf(d, x .+ 2π .* k) ≈ logpdf(d, x)
        end
    end

    function test_concentrates(process; t=1e-6, n=200, tol=0.1)
        x₀ = rand(statdist(process))
        samples = rand(transdist(process, t, x₀), n)
        @test maximum(abs, TorusEvol.cmod(samples .- x₀)) < tol
    end

    function accurate_logpdf(wn::WrappedNormal, X::AbstractMatrix{<:Real})
        windings = TorusEvol.twoπ_hyper_cube(30, size(X, 1))
        d = size(X, 1); n = size(X, 2); m = size(windings, 2)
        a = reshape(TorusEvol.cmod.(X), d, n, :) .+ reshape(windings, d, :, m)
        lps = reshape(logpdf(wn.𝛷, reshape(a, d, :)), n, m)
        vec(logsumexp(lps; dims=2))
    end
end
