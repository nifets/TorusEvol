module TorusEvolMakieExt

using TorusEvol, Makie
using Distributions: logpdf, cov
using LinearAlgebra: cholesky, diag, Symmetric
using Makie: GeometryBasics
using TorusEvol: WrappedDiffusionTransition, CTMC, transmat, num_states, isperiodic
import TorusEvol: substitutionplot, substitutionplot!, regimespans, regimespans!, transitionplot, transitionplot!

const TorusDensity = Union{WrappedNormal, WrappedDiffusionTransition}
const TorusProcess = Union{WrappedDiffusion, ResettingProcess}
const ContinuousProcess = Union{TorusProcess, OrnsteinUhlenbeck}

resolve(value, default) = value === Makie.automatic ? default : value

faded(colour, alpha) = (rgba = Makie.to_color(colour); RGBAf(rgba.r, rgba.g, rgba.b, rgba.alpha * alpha))

angle_grid(n) = range(-π, π; length=n)

function plot_grid(p::TorusProcess, n)
    length(p) == 2 || throw(ArgumentError("2-D plots need a 2-D torus process"))
    return angle_grid(n), angle_grid(n)
end

function plot_grid(p::OrnsteinUhlenbeck, n)
    length(p) == 2 || throw(ArgumentError("2-D plots need a 2-D OU process"))
    deviations = sqrt.(diag(Matrix(cov(statdist(p)))))
    return Tuple(range(p.μ[k] - 3deviations[k], p.μ[k] + 3deviations[k]; length=n) for k in 1:2)
end

density_grid(d, xs, ys) =
    reshape(exp.(logpdf(d, reduce(hcat, vec([[x, y] for x in xs, y in ys])))), length(xs), length(ys))

function Makie.convert_arguments(::PointBased, d::TorusDensity, n::Integer=200)
    length(d) == 1 || throw(ArgumentError("lines/scatter need a 1-D density; use heatmap for 2-D"))
    θs = angle_grid(n)
    return (θs, exp.(logpdf(d, permutedims(θs))))
end

function Makie.convert_arguments(::GridBased, d::TorusDensity, n::Integer=200)
    length(d) == 2 || throw(ArgumentError("heatmap/contour/surface need a 2-D density"))
    θs = angle_grid(n)
    return (θs, θs, density_grid(d, θs, θs))
end

Makie.convert_arguments(trait::PointBased, p::TorusProcess, n::Integer=200) = Makie.convert_arguments(trait, statdist(p), n)

function Makie.convert_arguments(::GridBased, p::ContinuousProcess, n::Integer=200)
    xs, ys = plot_grid(p, n)
    return (xs, ys, density_grid(statdist(p), xs, ys))
end

function Makie.convert_arguments(trait::Makie.ArrowLike, p::ContinuousProcess, n::Integer=20)
    xs, ys = plot_grid(p, n)
    drifts = [drift(p, [x, y]) for x in xs, y in ys]
    return Makie.convert_arguments(trait, xs, ys, first.(drifts), last.(drifts))
end

function Makie.convert_arguments(::Type{<:StreamPlot}, p::ContinuousProcess)
    xs, ys = plot_grid(p, 2)
    return (x -> Point2f(drift(p, [x[1], x[2]])...), Rect2d(first(xs), first(ys), last(xs) - first(xs), last(ys) - first(ys)))
end

stationary_axes(p::OrnsteinUhlenbeck) = cholesky(Symmetric(Matrix(cov(statdist(p))))).L

function Makie.convert_arguments(::PointBased, p::OrnsteinUhlenbeck, scale::Real=2)
    length(p) == 2 || throw(ArgumentError("stationary ellipses need a 2-D OU process; use mesh or wireframe in 3-D"))
    axes = stationary_axes(p)
    return ([Point2f((p.μ .+ scale .* (axes * [cos(θ), sin(θ)]))...) for θ in range(0, 2π; length=100)],)
end

function Makie.convert_arguments(::Type{<:Union{Mesh, Wireframe}}, p::OrnsteinUhlenbeck, scale::Real=2)
    length(p) == 3 || throw(ArgumentError("stationary ellipsoids need a 3-D OU process"))
    sphere = GeometryBasics.mesh(GeometryBasics.Tesselation(GeometryBasics.Sphere(Point3f(0), 1.0f0), 32))
    axes = stationary_axes(p)
    positions = [Point3f((p.μ .+ scale .* (axes * collect(vertex)))...) for vertex in GeometryBasics.coordinates(sphere)]
    return (GeometryBasics.Mesh(positions, GeometryBasics.faces(sphere)),)
end

Makie.convert_arguments(::GridBased, c::CTMC, t::Real) =
    (1:num_states(c), 1:num_states(c), permutedims(transmat(c, t)))

wraps_between(positions) = [false; [any(abs.(b .- a) .> π) for (a, b) in zip(positions, positions[2:end])]]

function insert_breaks(items, breaks, filler)
    broken = [first(items)]
    for k in 2:length(items)
        breaks[k] && push!(broken, filler)
        push!(broken, items[k])
    end
    return broken
end

function Makie.convert_arguments(::PointBased, path::Trajectory)
    domain(path.process) isa AbstractVector && return (Point2f.(path.ts, path.states),)
    length(path.process) == 1 || throw(ArgumentError("use plot(path) for 2-D and 3-D trajectories"))
    breaks = isperiodic(domain(path.process)) ? wraps_between(path.states) : falses(length(path))
    return (insert_breaks(Point2f.(path.ts, only.(path.states)), breaks, Point2f(NaN)),)
end

@recipe TrajectoryPlot (path,) begin
    coordinates = Makie.automatic
    wraps = Makie.automatic
    color = nothing
    colormap = :viridis
    colorrange = Makie.automatic
    linewidth = 2
    tail = nothing
    head = true
    headcolor = :white
    jumps = Makie.automatic
    jumpcolor = :white
end

default_coordinates(space::Tuple) = (index = findfirst(isperiodic, space); state -> state[index])
default_coordinates(_) = identity

default_wraps(space::Tuple, coordinates) = coordinates === Makie.automatic && any(isperiodic, space)
default_wraps(space, _) = isperiodic(space)

position_function(path, coordinates) = resolve(coordinates, default_coordinates(domain(path.process)))

function path_points(path, coordinates)
    position = position_function(path, coordinates)
    dimension = length(position(first(path.states)))
    2 <= dimension <= 3 || throw(ArgumentError("trajectory plots need 2-D or 3-D coordinates"))
    return [Point{dimension,Float32}(position(state)...) for state in path.states]
end

window(n, tail) = isnothing(tail) ? (1:n) : (max(1, n - tail + 1):n)

function path_colours(values, colormap, colorrange, fades)
    low, high = extrema(values)
    limits = resolve(colorrange, low == high ? (low, low + 1) : (low, high))
    palette = Makie.to_colormap(colormap)
    return [faded(Makie.interpolated_getindex(palette, value, limits), fade) for (value, fade) in zip(values, fades)]
end

function Makie.plot!(plot::TrajectoryPlot)
    inputs = (plot.path, plot.coordinates, plot.wraps, plot.color, plot.colormap, plot.colorrange, plot.tail)
    geometry = lift(inputs...) do path, coordinates, wraps, color, colormap, colorrange, tail
        points = path_points(path, coordinates)
        visible = window(length(points), tail)
        fades = isnothing(tail) ? ones(length(visible)) : range(0, 1; length=length(visible))
        colours = path_colours(Float64.(something(color, path.ts))[visible], colormap, colorrange, fades)
        wrapping = resolve(wraps, default_wraps(domain(path.process), coordinates))
        breaks = wrapping ? wraps_between(points[visible]) : falses(length(visible))
        return (; line=insert_breaks(points[visible], breaks, first(points) * NaN),
                colours=insert_breaks(colours, breaks, RGBAf(0, 0, 0, 0)), head=[last(points)])
    end
    jump_segments = lift(plot.path, plot.coordinates, plot.jumps, plot.tail) do path, coordinates, jumps, tail
        points = path_points(path, coordinates)
        visible = window(length(points), tail)
        [points[i] for k in resolve(jumps, findall(path.jumps)) if k > first(visible) for i in (k - 1, k)]
    end
    lines!(plot, lift(g -> g.line, geometry); color=lift(g -> g.colours, geometry), linewidth=plot.linewidth)
    linesegments!(plot, jump_segments; color=plot.jumpcolor, linestyle=:dash, linewidth=plot.linewidth)
    scatter!(plot, lift(g -> g.head, geometry); color=plot.headcolor, markersize=12,
             strokecolor=:black, strokewidth=1, visible=plot.head)
    return plot
end

function Makie.preferred_axis_type(plot::TrajectoryPlot)
    path = plot.path[]
    return length(position_function(path, plot.coordinates[])(first(path.states))) == 3 ? LScene : Axis
end

@recipe RegimePlot (process,) begin
    colours = Makie.automatic
    levels = 4
    alpha = 0.5
end

function Makie.plot!(plot::RegimePlot)
    process = plot.process[]
    colours = resolve(plot.colours[], Makie.wong_colors()[eachindex(process.regimes)])
    levels = plot.levels[] isa Integer ? fill(plot.levels[], length(process.regimes)) : plot.levels[]
    for (regime, colour, level) in zip(process.regimes, colours, levels)
        torus = regime[findfirst(component -> isperiodic(domain(component)), regime)]
        contour!(plot, torus; color=(colour, plot.alpha[]), levels=level)
    end
    return plot
end

default_aminoacid(path::Trajectory) = first(path.states) isa Integer ? identity :
    (index = findfirst(space -> space isa AbstractVector, Base.tail(domain(path.process))) + 1; state -> state[index])

@recipe SubstitutionPlot (path,) begin
    coordinate = Makie.automatic
    order = CHEMICAL_ORDER
    bands = true
    bandcolours = :Set2
    bandalpha = 0.35
    color = :black
    linewidth = 1.5
end

function Makie.plot!(plot::SubstitutionPlot)
    order = plot.order[]
    classes = chemical_class.(order)
    if plot.bands[]
        palette = Makie.to_colormap(plot.bandcolours[])
        for (k, class) in enumerate(CHEMICAL_CLASSES)
            rows = findall(==(class), classes)
            isempty(rows) && continue
            hspan!(plot, first(rows) - 0.5, last(rows) + 0.5; color=faded(palette[k], plot.bandalpha[]))
        end
    end
    rank = Dict(AMINO_ACID_IDS[aa] => i for (i, aa) in enumerate(order))
    steps = lift(plot.path, plot.coordinate) do path, coordinate
        aminoacid = resolve(coordinate, default_aminoacid(path))
        Point2f.(path.ts, [rank[aminoacid(state)] for state in path.states])
    end
    stairs!(plot, steps; step=:post, color=plot.color, linewidth=plot.linewidth)
    return plot
end

@recipe RegimeSpans (path,) begin
    colours = Makie.automatic
    alpha = 1.0
end

function Makie.plot!(plot::RegimeSpans)
    spans = lift(plot.path, plot.colours, plot.alpha) do path, colours, alpha
        labels = first.(path.states)
        palette = resolve(colours, Makie.wong_colors())
        starts = [1; findall(!iszero, diff(labels)) .+ 1]
        return (; lows=path.ts[starts], highs=[path.ts[starts[2:end]]; last(path.ts)],
                colours=[faded(palette[labels[k]], alpha) for k in starts])
    end
    vspan!(plot, lift(s -> s.lows, spans), lift(s -> s.highs, spans); color=lift(s -> s.colours, spans))
    return plot
end

@recipe TransitionPlot (process, t) begin
    order = CHEMICAL_ORDER
    boundaries = true
    colormap = :viridis
    colorrange = (1e-4, 1)
end

function Makie.plot!(plot::TransitionPlot)
    order = plot.order[]
    indices = [AMINO_ACID_IDS[aa] for aa in order]
    matrix = lift((process, t) -> permutedims(transmat(process, t)[indices, indices]), plot.process, plot.t)
    heatmap!(plot, matrix; colorscale=log10, colormap=plot.colormap, colorrange=plot.colorrange)
    if plot.boundaries[]
        classes = chemical_class.(order)
        boundaries = [k + 0.5 for k in 1:length(classes)-1 if classes[k] != classes[k+1]]
        hlines!(plot, boundaries; color=:white, linewidth=0.8)
        vlines!(plot, boundaries; color=:white, linewidth=0.8)
    end
    return plot
end

Makie.plottype(d::Union{TorusDensity, TorusProcess}) = length(d) == 1 ? Lines : Heatmap
Makie.plottype(p::OrnsteinUhlenbeck) = length(p) == 3 ? Wireframe : Contour
Makie.plottype(::RegimeProcess) = RegimePlot

function Makie.plottype(path::Trajectory)
    domain(path.process) isa AbstractVector && return Stairs
    return domain(path.process) isa Tuple || length(path.process) > 1 ? TrajectoryPlot : Lines
end

end
