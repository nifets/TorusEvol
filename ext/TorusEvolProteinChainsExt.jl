module TorusEvolProteinChainsExt

using TorusEvol, ProteinChains
using ProteinChains: Backboner
import TorusEvol: sites, protein_chain

function sites(chain::ProteinChain)
    φs = Union{Missing,Float64}[missing; ProteinChains.phi_angles(chain)]
    ψs = Union{Missing,Float64}[ProteinChains.psi_angles(chain); missing]
    calphas = get_backbone(chain)[:, 2, :]
    return [(AMINO_ACID_IDS[aa], [φ, ψ], collect(x)) for (aa, φ, ψ, x) in zip(chain.sequence, φs, ψs, eachcol(calphas))]
end

function protein_chain(aminoacids, φs, ψs; ωs=fill(π, length(φs) - 1), geometry=DEFAULT_BACKBONE_GEOMETRY, id="A")
    n = length(φs)
    lengths = repeat([geometry.N_Ca_length, geometry.Ca_C_length, geometry.C_N_length], n)[1:end-1]
    angles = repeat([geometry.N_Ca_C_angle, geometry.Ca_C_N_angle, geometry.C_N_Ca_angle], n)[1:end-2]
    torsions = vec(permutedims(hcat(ψs[1:end-1], ωs, φs[2:end])))
    bonds = Backboner.ChainedBonds(Float64.(lengths), Float64.(angles), Float64.(torsions))
    return ProteinChain(id, get_atoms(Backboner.Backbone(bonds)), String(AMINO_ACIDS[aminoacids]))
end

protein_chain(sites::AbstractVector{<:Tuple}; kwargs...) =
    protein_chain(first.(sites), [site[2][1] for site in sites], [site[2][2] for site in sites]; kwargs...)

end
