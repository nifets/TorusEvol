const AMINO_ACIDS = collect("ARNDCQEGHILKMFPSTWYV")
const AMINO_ACID_IDS = Dict(aa => i for (i, aa) in enumerate(AMINO_ACIDS))

const AMINO_ACID_DATA = Dict(first(record.one_letter_code) => record for (code, record) in BioStructures.amino_acid_data
                             if code == record.three_letter_code)

three_letter(aa::Char) = titlecase(AMINO_ACID_DATA[aa].three_letter_code)
three_letter(id::Integer) = three_letter(AMINO_ACIDS[id])

chemical_class(aa::Char) = AMINO_ACID_DATA[aa].type
chemical_class(id::Integer) = chemical_class(AMINO_ACIDS[id])

const CHEMICAL_CLASSES = ["Aliphatic", "Cyclic", "Sulfuric", "Aromatic", "Hydroxylic", "Amide", "Acidic", "Basic"]
const CHEMICAL_ORDER = sort(AMINO_ACIDS; by=aa -> (findfirst(==(chemical_class(aa)), CHEMICAL_CLASSES), aa))

aminoacid(residue::BioStructures.AbstractResidue) =
    AMINO_ACID_IDS[Char(BioStructures.threeletter_to_aa[BioStructures.resname(residue)])]

calpha(residue::BioStructures.AbstractResidue) = BioStructures.coords(residue["CA"])

observed_angle(angle::Real) = isnan(angle) ? missing : angle

function sites(chain::BioStructures.Chain)
    selector = BioStructures.standardselector
    residues = BioStructures.collectresidues(chain, selector)
    ϕs = BioStructures.phiangles(chain, selector)
    ψs = BioStructures.psiangles(chain, selector)
    return [(aminoacid(r), Union{Missing,Float64}[observed_angle(ϕ), observed_angle(ψ)], calpha(r)) for (r, ϕ, ψ) in zip(residues, ϕs, ψs)]
end

sites(pdbid::AbstractString, chainid::AbstractString; dir=mktempdir()) =
    sites(BioStructures.retrievepdb(pdbid; dir)[chainid])


function protein_chain end
