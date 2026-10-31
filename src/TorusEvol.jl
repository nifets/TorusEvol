module TorusEvol

using Statistics
using Random
using Distributions
using PDMats
import DomainSets
import HCubature
import FastGaussQuadrature

using LinearAlgebra
using LogExpFunctions

import BioStructures

include("processes/AbstractProcess.jl")
include("quadrature.jl")
include("processes/WrappedNormal.jl")
include("processes/WrappedDiffusion.jl")
include("processes/ResettingProcess.jl")
include("processes/CTMC.jl")
include("processes/TupleProduct.jl")
include("processes/RegimeProcess.jl")
include("processes/OrnsteinUhlenbeck.jl")
include("processes/marginalisation.jl")

include("objects/proteins.jl")
include("plotting.jl")

export
    WrappedNormal, WrappedDiffusion, ResettingProcess, substitution_process,
    statdist, transdist, transdist!, jointlogpdf!, drift, Trajectory, trajectory, advance, randtrans_event,
    TupleProduct, RegimeProcess, ProductProcess, frozen_regimes, switching_regimes, regime_probabilities,
    domain, Grid, Adaptive, quadrature, integrate,
    AMINO_ACIDS, AMINO_ACID_IDS, CHEMICAL_CLASSES, CHEMICAL_ORDER, three_letter, chemical_class, sites, protein_chain,
    substitutionplot, substitutionplot!, regimespans, regimespans!, transitionplot, transitionplot!,
    OrnsteinUhlenbeck, descendants_logpdf, ancestral_posterior

end #TorusEvol
