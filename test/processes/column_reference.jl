@testsnippet ColumnReference begin
    using TorusEvol: ULogarithmic, ObservedState, TKF92State, RegimeTransition, Marginalise, column, inserted_regime,
                     coordinate_statdist, coordinate_stardist, destination
    function column_logpdf(p::RegimeProcess, ts, sequences, o::ObservedState{<:TKF92State}, positions; quadrature_rule=Grid())
        state = o.state
        present = findall(Base.tail(column(state)))
        sites = [sequences[d][positions[d]] for d in present]
        if !state.link.ancestor
            inserted = inserted_regime(state.regimes, only(present))
            site = only(sites)
            return coalesce(site.regime, inserted) == inserted ?
                logpdf(coordinate_statdist(p, inserted), site.coordinates, Marginalise(quadrature_rule)) : -Inf
        end
        regime, transitions = state.regimes
        present_transitions = RegimeTransition[transitions[d] for d in present]
        all(coalesce(site.regime, destination(regime, transition)) == destination(regime, transition)
            for (site, transition) in zip(sites, present_transitions)) || return -Inf
        return logpdf(coordinate_stardist(p, ts[present], regime, present_transitions; quadrature_rule), [site.coordinates for site in sites])
    end
end
