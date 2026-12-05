### A Pluto.jl notebook ###
# v1.0.4

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 9a382f0f-7cce-46d6-86f0-d3ceaaf1a266
begin
	import Pkg; Pkg.activate(@__DIR__)
	using Revise
end

# ╔═╡ f8397f94-ca65-11f1-a14b-898d1aac40eb
begin
	using TorusEvol

	using Distributions
	using LinearAlgebra
	using Random
	using Statistics

	using Backboner
	using ProteinChains
	using ProtPlot
	using BioStructures
	using Downloads
	
	using WGLMakie
	WGLMakie.activate!()
	WGLMakie.Bonito.configure_server!(listen_port = 9385)


	using PlutoUI
end

# ╔═╡ 05824521-2532-47e4-9274-c1ed69029496
md"""
# Modelling protein residue evolution 
"""

# ╔═╡ 4ea820d3-9056-4011-9399-0dfab5d5c6db
begin
    chemical_labels = three_letter.(CHEMICAL_ORDER)
    class_legend(position) = Legend(position, reverse([PolyElement(color=(colour, 0.35)) for colour in Makie.to_colormap(:Set2)[1:8]]),
                                    reverse(CHEMICAL_CLASSES); framevisible=false)
end

# ╔═╡ 9566cb64-efe7-47c7-aa3c-f6a077c3d3a6
function substitution_plot(path::Trajectory)
    fig = Figure(size=(800, 450))
    ax = Axis(fig[1, 1]; xlabel="t", yticks=(1:20, chemical_labels),
              limits=((first(path.ts), last(path.ts)), (0.5, 20.5)), yzoomlock=true, ypanlock=true)
    substitutionplot!(ax, path)
    class_legend(fig[1, 2])
    return fig
end

# ╔═╡ c1ba3480-ce41-45de-8680-8417451a8453
wag = substitution_process(:WAG)

# ╔═╡ f7f39052-fc42-41ca-a96a-d65a60eac72d
substitution_plot(trajectory(wag, 1, 0:0.01:5))

# ╔═╡ 9b5b9184-d115-448f-863a-e99a16544568
@bind t_aa PlutoUI.Slider(0.0:0.05:5.0; default=0.5, show_value=true)

# ╔═╡ 9cb41e9e-6735-4186-8546-a8492387cdfd
let
    fig = Figure(size=(560, 450))
    ax = Axis(fig[1, 1]; xticks=(1:20, chemical_labels), yticks=(1:20, chemical_labels),
              xticklabelrotation=π/2, aspect=DataAspect(), yreversed=true, title="P(t) = exp(tQ)")
    transitionplot!(ax, wag, t_aa)
    Colorbar(fig[1, 2]; colormap=:viridis, colorrange=(1e-4, 1), scale=log10)
    fig
end

# ╔═╡ 66da491a-efc2-4823-982f-a0fc1de4ab1a
@bind tick PlutoUI.Clock(0.03)

# ╔═╡ 2dacebd9-ade0-439b-98f8-cf4aa841df07
begin
    wag_frequencies = probs(statdist(substitution_process(:WAG)))
    tilt(favoured) = normalize(wag_frequencies .* [aa in favoured ? 4.0 : 1.0 for aa in AMINO_ACIDS], 1)
    reset_rate = 0.5
    regime_names = ["helix", "sheet", "coil"]
    regime_colours = [:cyan, :lime, :orange]
    regimes = RegimeProcess(switching_regimes([0.4, 0.3, 0.3], 0.3), [
        (substitution_process(:WAG; frequencies=tilt("AELMQKR")), ResettingProcess(WrappedDiffusion(-1.1, -0.7, 0.6, 0.6, 1.0, 1.0, 0.3), reset_rate)),
        (substitution_process(:WAG; frequencies=tilt("VIYFWT")), ResettingProcess(WrappedDiffusion(-2.1, 2.3, 0.7, 0.7, 1.0, 1.0, -0.3), reset_rate)),
        (substitution_process(:WAG; frequencies=tilt("GPNDS")), ResettingProcess(WrappedDiffusion(-1.5, 1.0, 1.4, 1.6, 0.8, 0.8, 0.0), reset_rate)),
    ])
end

# ╔═╡ 60385f6f-2332-4b24-93cf-5affd748d720
begin
    regime_dt = 0.01
    regime_window = 300
    regime_live = Observable(trajectory(regimes, rand(statdist(regimes)),
                                        collect(range(0, regime_dt * (regime_window - 1); length=regime_window))))
end

# ╔═╡ fb537475-6dc5-4887-9b97-5ae48ad23877
regime_labels = @lift [state.regime for state in $regime_live.states]

# ╔═╡ 5bbae58b-c08f-448f-bc0d-8280860c0d17
let
    fig = Figure(size=(650, 700))
    ax = Axis(fig[1, 1]; aspect=DataAspect(), limits=((-π, π), (-π, π)), xlabel="φ", ylabel="ψ",
              backgroundcolor=:black, xzoomlock=true, yzoomlock=true, xpanlock=true, ypanlock=true)

    current = Observable(last(regime_labels[]))
    on(regime_labels) do labels
        last(labels) == current[] || (current[] = last(labels))
    end
    streamplot!(ax, @lift(regimes.regimes[$current][2]); color=_ -> 0.0, colormap=[(:white, 0.3), (:white, 0.3)],
                linewidth=0.8, arrow_size=7, density=0.5, gridsize=(40, 40), stepsize=0.01)
    plot!(ax, regimes; colours=regime_colours, levels=[4, 4, 2], alpha=0.4)
    plot!(ax, regime_live; color=regime_labels, colormap=regime_colours, colorrange=(1, 3), tail=regime_window)

    Legend(fig[2, 1],
           [[PolyElement(color=colour) for colour in regime_colours],
            [MarkerElement(marker=:circle, color=:white, strokecolor=:black, strokewidth=1)]],
           [regime_names, ["current state"]],
           ["regime", "trajectory"]; orientation=:horizontal, framevisible=false, nbanks=1)
    fig
end

# ╔═╡ 96b4142d-f36d-44f6-b4c0-d8dd3956e195
let
    fig = Figure(size=(700, 500))
    ax = Axis(fig[1, 1]; xlabel="t", yticks=(1:20, chemical_labels), yzoomlock=true, ypanlock=true)
    regimespans!(ax, regime_live; colours=regime_colours, alpha=0.25)
    substitutionplot!(ax, regime_live; bands=false)
    on(regime_live) do path
        limits!(ax, first(path.ts), last(path.ts), 0.5, 20.5)
    end

    Legend(fig[1, 2], [PolyElement(color=(colour, 0.25)) for colour in regime_colours], regime_names, "regime";
           framevisible=false)
    fig
end

# ╔═╡ fc69c144-d021-4c1c-915a-c7be6aa7ed7d
begin
    function residue_template(code::AbstractString)
        cif = BioStructures.MMCIFDict(Downloads.download("https://files.rcsb.org/ligands/view/$(code).cif"))
        names = cif["_chem_comp_atom.atom_id"]
        elements = cif["_chem_comp_atom.type_symbol"]
        coordinate(axis) = parse.(Float64, cif["_chem_comp_atom.pdbx_model_Cartn_$(axis)_ideal"])
        heavy = [element != "H" && name != "OXT" for (name, element) in zip(names, elements)]
        kept = names[heavy]
        index = Dict(name => i for (i, name) in enumerate(kept))
        bonds = [(index[a], index[b]) for (a, b) in zip(cif["_chem_comp_bond.atom_id_1"], cif["_chem_comp_bond.atom_id_2"])
                 if haskey(index, a) && haskey(index, b)]
        positions = permutedims(hcat(coordinate("x"), coordinate("y"), coordinate("z")))[:, heavy]
        return (; names=kept, elements=elements[heavy], positions, bonds)
    end

    templates = Dict(aa => residue_template(uppercase(three_letter(aa))) for aa in AMINO_ACIDS)
end

# ╔═╡ a5de6428-3d70-4714-b014-897fba960931
function kabsch(source, target)
    source_centre, target_centre = mean(source; dims=2), mean(target; dims=2)
    U, _, V = svd((source .- source_centre) * (target .- target_centre)')
    rotation = V * Diagonal([1, 1, sign(det(V * U'))]) * U'
    return x -> rotation * (x .- source_centre) .+ target_centre
end

# ╔═╡ c83a2eb7-59e0-45bc-bdc5-28f3d69c3e92
let
    element_colours = Dict("C" => :gray70, "N" => :royalblue, "O" => :red, "S" => :gold)
    chain_length, middle = 11, 6
    max_atoms, max_bonds = 40, 64
    neighbour = AMINO_ACID_IDS['A']
    hidden = RGBAf(0, 0, 0, 0)
    pad(items, n, filler) = [items; fill(filler, n - length(items))]
    regime_mean(regime) = TorusEvol.unwrapped(statdist(regimes.regimes[regime][2])).μ

    frame = lift(regime_live) do path
        (; regime, coordinates) = last(path.states)
        aa, (φ, ψ) = coordinates
        context_φ, context_ψ = regime_mean(regime)
        aminoacids = [k == middle ? aa : neighbour for k in 1:chain_length]
        φs = [k == middle ? φ : context_φ for k in 1:chain_length]
        ψs = [k == middle ? ψ : context_ψ for k in 1:chain_length]
        backbone = get_backbone(protein_chain(aminoacids, φs, ψs))
        centre = backbone[:, 2, middle]
        anchor = kabsch(backbone[:, :, middle], Matrix(ProteinChains.STANDARD_RESIDUE))
        shift(x) = Point3f(anchor(x)...)

        trace = [shift(backbone[:, atom, residue]) for residue in 1:chain_length for atom in 1:3]
        trace_colours = [Makie.to_color(atom == 1 ? :royalblue : :gray70) for residue in 1:chain_length for atom in 1:3]

        atoms, atom_colours, bonds, bond_colours = Point3f[], RGBAf[], Point3f[], RGBAf[]
        for residue in 1:chain_length
            template = templates[AMINO_ACIDS[aminoacids[residue]]]
            alpha = residue == middle ? 1.0 : 0.3
            anchors = [findfirst(==(name), template.names) for name in ("N", "CA", "C")]
            place = kabsch(template.positions[:, anchors], backbone[:, :, residue])
            placed = [shift(place(x)) for x in eachcol(template.positions)]
            oxygen = findfirst(==("O"), template.names)
            if residue < chain_length
                carbon, alpha_carbon, next_nitrogen = backbone[:, 3, residue], backbone[:, 2, residue], backbone[:, 1, residue + 1]
                placed[oxygen] = shift(carbon .+ 1.23 .* normalize(normalize(carbon .- alpha_carbon) .+ normalize(carbon .- next_nitrogen)))
            end
            for k in eachindex(placed)
                template.names[k] in ("N", "CA", "C") && continue
                push!(atoms, placed[k])
                push!(atom_colours, RGBAf(Makie.to_color(element_colours[template.elements[k]]), alpha))
            end
            for (i, j) in template.bonds
                append!(bonds, (placed[i], placed[j]))
                append!(bond_colours, fill(RGBAf(0.8, 0.8, 0.8, alpha), 2))
            end
        end

        title = "$(three_letter(aa)) · $(regime_names[regime])"
        return (; trace, trace_colours,
                atoms=pad(atoms, max_atoms, Point3f(NaN)), atom_colours=pad(atom_colours, max_atoms, hidden),
                bonds=pad(bonds, 2max_bonds, Point3f(NaN)), bond_colours=pad(bond_colours, 2max_bonds, hidden), title)
    end

    fig = Figure(size=(600, 600))
    ax = LScene(fig[1, 1]; show_axis=false)
    scatter!(ax, [Point3f(-16), Point3f(16)]; color=:transparent)
    lines!(ax, @lift($frame.trace); color=:gray40, linewidth=6)
    meshscatter!(ax, @lift($frame.trace); color=@lift($frame.trace_colours), markersize=0.3)
    linesegments!(ax, @lift($frame.bonds); color=@lift($frame.bond_colours), linewidth=4)
    meshscatter!(ax, @lift($frame.atoms); color=@lift($frame.atom_colours), markersize=0.35)
    Label(fig[0, 1], @lift($frame.title); fontsize=18, tellwidth=false)
    fig
end

# ╔═╡ 185e7473-78fc-4a4d-8c33-42a714553df2
let tick
    regime_live[] = advance(regime_live[], regime_dt)
    nothing
end

# ╔═╡ 054ce212-65a4-448e-ba56-ea18d636c5fa
md"""
## A whole protein, every site evolving independently
"""

# ╔═╡ 5f738cd7-96cc-4f73-a868-2ee53162a870
begin
    protein = sites("1UBQ", "A")
    protein_dt = 0.001
    initial_states = map(protein) do (aa, angles, _)
        regime = mode(regime_posterior(regimes, (aa, angles)))
        filled = coalesce.(angles, last(rand(TorusEvol.coordinate_statdist(regimes, regime))))
        RegimeState(regime, (aa, filled))
    end
end

# ╔═╡ ac248b07-a970-40d7-98ff-5b78f63fa2d7
begin
    protein_live = Observable(initial_states)
    protein_time = Observable(0.0)
end

# ╔═╡ fb18a413-ea38-44de-8f0c-67ebbddaab85
begin
    ribbon_style = (; coil_diameter=Ref(0.4), coil_spline_quality=Ref(10), coil_slice_quality=Ref(10),
                    helix_width=Ref(2.0), helix_thickness=Ref(0.5), helix_spline_quality=Ref(10), helix_slice_quality=Ref(10),
                    strand_width=Ref(2.0), strand_thickness=Ref(0.5), strand_spline_quality=Ref(10),
                    strand_arrow_head_length=Ref(5), strand_arrow_head_width=Ref(3.5))

    ribbon_surface(::Val{ProtPlot.HELIX}, range, backbone) =
        (ProtPlot.helix_surface(ribbon_style, range, backbone[:, 2, :]), range)
    ribbon_surface(::Val{ProtPlot.STRAND}, range, backbone) =
        (ProtPlot.strand_surface(ribbon_style, range, backbone[:, 2, :], ProtPlot.ASS.get_oxygen_positions(backbone)), range)
    function ribbon_surface(::Val{ProtPlot.COIL}, range, backbone)
        adjusted = max(1, first(range) - 1):min(size(backbone, 3), last(range) + 1)
        return ProtPlot.coil_surface(ribbon_style, adjusted, backbone[:, 2, :]), adjusted
    end

    function ribbon_mesh(backbone, colours)
        secondary = only(ProtPlot.ASS.assign_secondary_structure([backbone]))
        vertices, faces, vertex_colours = Point3f[], Makie.GeometryBasics.GLTriangleFace[], RGBAf[]
        for (structure, range) in ProtPlot.segments(ProtPlot.clean_secondary_structure!(secondary))
            surface, adjusted = ribbon_surface(Val(structure), range, backbone)
            weights = [0.5; ones(length(adjusted) - 2); 0.5]
            expanded = vec(ProtPlot.expand_colors(colours[adjusted], size(surface, 2), weights))
            ProtPlot.grid_to_mesh!(vertices, faces, vertex_colours, surface, RGBAf.(expanded))
        end
        return Makie.GeometryBasics.normal_mesh(Makie.GeometryBasics.Mesh(vertices, faces)), vertex_colours
    end
end

# ╔═╡ 100b9e4c-efbb-4fe7-a819-a59d0f28f64c
let
    rebuild(states) = get_backbone(protein_chain([s.coordinates[1] for s in states], [s.coordinates[2][1] for s in states], [s.coordinates[2][2] for s in states]))
    reference = rebuild(initial_states)[:, 2, :]

    frame = lift(protein_live) do states
        backbone = rebuild(states)
        align = kabsch(backbone[:, 2, :], reference)
        aligned = reshape(reduce(hcat, align.(eachcol(reshape(backbone, 3, :)))), size(backbone))
        colours = [Makie.to_color(regime_colours[state.regime]) for state in states]
        surface, vertex_colours = ribbon_mesh(aligned, colours)
        return (; surface, vertex_colours)
    end

    fig = Figure(size=(700, 650))
    ax = LScene(fig[1, 1]; show_axis=false)
    lines!(ax, Point3f.(eachcol(reference)); color=(:gray, 0.3), linewidth=3)
    mesh!(ax, @lift($frame.surface); color=@lift($frame.vertex_colours))
    Label(fig[0, 1], @lift("t = $(round($protein_time; digits=2))");
          fontsize=16, tellwidth=false)
    Legend(fig[2, 1], [[PolyElement(color=colour) for colour in regime_colours]; LineElement(color=(:gray, 0.3), linewidth=3)],
           [regime_names; "start (Cα)"]; orientation=:horizontal, framevisible=false)
    fig
end

# ╔═╡ 31446b18-53bb-4da3-98cc-36074ce4bca6
@bind protein_tick PlutoUI.Clock(0.1)

# ╔═╡ ddc118d4-4f4a-4478-afeb-ea039897d120
let protein_tick
    protein_live[] = [rand(transdist(regimes, protein_dt, state)) for state in protein_live[]]
    protein_time[] += protein_dt
    nothing
end

# ╔═╡ f7f36f3b-ffd8-451b-aa5a-1f3c2d24e894
md"""
## Insertions and deletions
"""

# ╔═╡ 7cc5065b-52b1-4b9e-b30c-d01436ccd2d4
indels = SequenceProcess(TKF92(λ=0.1, μ=0.102, r=0.4), regimes)

# ╔═╡ 3fdb6b48-9d70-4b32-a1ac-504bac459475
begin
    indel_live = Observable(RegimeSequence(initial_states))
    indel_time = Observable(0.0)
    indel_lengths = Observable(Point2f[(0, length(initial_states))])
end

# ╔═╡ a92551f1-2232-4481-b56c-628ac057e2cc
let
    rebuild(coordinates) = get_backbone(protein_chain(first.(coordinates), [c[2][1] for c in coordinates], [c[2][2] for c in coordinates]))
    frame = lift(indel_live) do sequence
        colours = [Makie.to_color(regime_colours[regime]) for regime in sequence.regimes]
        surface, vertex_colours = ribbon_mesh(rebuild(sequence.coordinates), colours)
        return (; surface, vertex_colours)
    end
    fig = Figure(size=(700, 800))
    ax = LScene(fig[1, 1]; show_axis=false)
    mesh!(ax, @lift($frame.surface); color=@lift($frame.vertex_colours))
    Label(fig[0, 1], @lift("t = $(round($indel_time; digits=2)) · $(length($indel_live)) sites"); fontsize=16, tellwidth=false)
    length_axis = Axis(fig[2, 1]; height=120, xlabel="t", ylabel="length")
    lines!(length_axis, indel_lengths)
    on(_ -> autolimits!(length_axis), indel_lengths)
    Legend(fig[3, 1], [PolyElement(color=colour) for colour in regime_colours], regime_names;
           orientation=:horizontal, framevisible=false)
    fig
end

# ╔═╡ a1bbbb76-b38e-48a3-a60b-f9a385b43c22
@bind indel_tick PlutoUI.Clock(0.1)

# ╔═╡ 8a646beb-d1d3-4dc1-b8b8-b8ae313d687c
let indel_tick
    indel_live[] = rand(transdist(indels, protein_dt, indel_live[]))
    indel_time[] += protein_dt
    push!(indel_lengths[], Point2f(indel_time[], length(indel_live[])))
    notify(indel_lengths)
    nothing
end

# ╔═╡ Cell order:
# ╟─05824521-2532-47e4-9274-c1ed69029496
# ╠═9a382f0f-7cce-46d6-86f0-d3ceaaf1a266
# ╠═f8397f94-ca65-11f1-a14b-898d1aac40eb
# ╠═4ea820d3-9056-4011-9399-0dfab5d5c6db
# ╠═9566cb64-efe7-47c7-aa3c-f6a077c3d3a6
# ╠═c1ba3480-ce41-45de-8680-8417451a8453
# ╠═f7f39052-fc42-41ca-a96a-d65a60eac72d
# ╠═9b5b9184-d115-448f-863a-e99a16544568
# ╠═9cb41e9e-6735-4186-8546-a8492387cdfd
# ╠═66da491a-efc2-4823-982f-a0fc1de4ab1a
# ╠═2dacebd9-ade0-439b-98f8-cf4aa841df07
# ╠═60385f6f-2332-4b24-93cf-5affd748d720
# ╠═fb537475-6dc5-4887-9b97-5ae48ad23877
# ╠═5bbae58b-c08f-448f-bc0d-8280860c0d17
# ╠═96b4142d-f36d-44f6-b4c0-d8dd3956e195
# ╠═fc69c144-d021-4c1c-915a-c7be6aa7ed7d
# ╠═a5de6428-3d70-4714-b014-897fba960931
# ╠═c83a2eb7-59e0-45bc-bdc5-28f3d69c3e92
# ╠═185e7473-78fc-4a4d-8c33-42a714553df2
# ╟─054ce212-65a4-448e-ba56-ea18d636c5fa
# ╠═5f738cd7-96cc-4f73-a868-2ee53162a870
# ╠═ac248b07-a970-40d7-98ff-5b78f63fa2d7
# ╠═fb18a413-ea38-44de-8f0c-67ebbddaab85
# ╠═100b9e4c-efbb-4fe7-a819-a59d0f28f64c
# ╠═31446b18-53bb-4da3-98cc-36074ce4bca6
# ╠═ddc118d4-4f4a-4478-afeb-ea039897d120
# ╟─f7f36f3b-ffd8-451b-aa5a-1f3c2d24e894
# ╠═7cc5065b-52b1-4b9e-b30c-d01436ccd2d4
# ╠═3fdb6b48-9d70-4b32-a1ac-504bac459475
# ╠═a92551f1-2232-4481-b56c-628ac057e2cc
# ╠═a1bbbb76-b38e-48a3-a60b-f9a385b43c22
# ╠═8a646beb-d1d3-4dc1-b8b8-b8ae313d687c
