module TorusEvolForwardDiffExt

using TorusEvol, ForwardDiff
using ForwardDiff: Dual, value, partials
import TorusEvol: AlignmentPosterior, AlignmentHMM, ColumnEmissions, log_evidence, posterior_marginals!, expected_logjoint

function log_evidence(model::AlignmentHMM, column_logpdf::ColumnEmissions{D}, lengths::Tuple) where {T,D<:Dual{T,Float64}}
    value_logpdf(s, positions) = value(column_logpdf(s, positions))
    value_model = AlignmentHMM(model.states, value.(model.transitions))
    posterior = AlignmentPosterior(value_model, value_logpdf, lengths)
    (; backward_matrix, transition_counts) = posterior_marginals!(similar(posterior.forward_matrix), posterior, value_logpdf)
    return Dual{T}(posterior.log_evidence, partials(expected_logjoint(model, column_logpdf, posterior, backward_matrix, transition_counts)))
end

end
