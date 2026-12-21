module TorusEvol

using Statistics
using Random
using Distributions
using PDMats
import DomainSets
import HCubature
import FastGaussQuadrature

using LinearAlgebra
import ExponentialUtilities: exponential!
using LogarithmicNumbers: ULogarithmic
using LogExpFunctions

import BioStructures

include("proteins.jl")

include("processes/abstract_process.jl")
include("quadrature.jl")
include("distributions/marginal.jl")
include("processes/star.jl")
include("distributions/labelled_categorical.jl")
include("distributions/wrapped_normal.jl")
include("processes/wrapped_diffusion.jl")
include("processes/resetting_process.jl")
include("processes/ctmc.jl")
include("distributions/tuple_product.jl")
include("processes/regime_process.jl")
include("processes/ornstein_uhlenbeck.jl")

include("alignments/alignments.jl")
include("alignments/alignment_hmm.jl")
include("alignments/marginalisation.jl")
include("alignments/tkf91.jl")
include("alignments/tkf92.jl")
include("alignments/row_conditional.jl")
include("processes/sequence_process.jl")

include("plotting.jl")

export
    WrappedNormal, WrappedDiffusion, ResettingProcess, substitution_process,
    statdist, transdist, transdist!, jointlogpdf!, drift, Trajectory, trajectory, advance,
    TupleProduct, RegimeProcess, RegimeState, ProductProcess, Marginalise, marginal, frozen_regimes, switching_regimes, regime_posterior,
    domain, Grid, Adaptive, quadrature, integrate,
    AMINO_ACIDS, AMINO_ACID_IDS, CHEMICAL_CLASSES, CHEMICAL_ORDER, three_letter, chemical_class, sites, protein_chain,
    substitutionplot, substitutionplot!, regimespans, regimespans!, transitionplot, transitionplot!,
    OrnsteinUhlenbeck, stardist, ancestral_posterior,
    Alignment, num_rows, sequence_lengths, AlignmentHMM, AlignmentPosterior, TKF91, TKF92, ObservedState, PathConditional, SequenceProcess, RegimeSequence

end #TorusEvol
