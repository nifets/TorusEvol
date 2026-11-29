struct Alignment
    columns::BitMatrix
end

function Alignment(branches::AbstractVector{Alignment})
    ancestor_length = first(sequence_lengths(first(branches)))
    insertions = [zeros(Int, ancestor_length + 1) for _ in branches]
    matched = falses(length(branches), ancestor_length)
    for (d, branch) in enumerate(branches)
        pos = 1
        for (ancestor, descendant) in eachcol(branch.columns)
            if ancestor
                matched[d, pos] = descendant
                pos += 1
            else
                insertions[d][pos] += 1
            end
        end
    end
    blocks = BitMatrix[]
    for pos in 1:ancestor_length+1
        for (d, counts) in enumerate(insertions)
            block = falses(length(branches) + 1, counts[pos])
            block[d+1, :] .= true
            push!(blocks, block)
        end
        pos <= ancestor_length && push!(blocks, reshape([true; matched[:, pos]], :, 1))
    end

    return Alignment(reduce(hcat, blocks; init=falses(length(branches) + 1, 0)))
end

Alignment(rows::AbstractVector{<:AbstractString}) =
    Alignment(BitMatrix([res ∉ "-." for seq in rows, res in seq]))

Base.length(a::Alignment) = size(a.columns, 2)
Base.:(==)(a::Alignment, b::Alignment) = a.columns == b.columns
Base.hash(a::Alignment, h::UInt) = hash(a.columns, h)
num_sequences(a::Alignment) = size(a.columns, 1)
sequence_lengths(a::Alignment) = vec(sum(a.columns; dims=2))

function Base.getindex(a::Alignment, rows, columns)
    selected = a.columns[rows, columns]
    return Alignment(selected[:, vec(any(selected; dims=1))])
end

Base.getindex(a::Alignment, rows::AbstractVector{<:Integer}) = a[rows, :]

function Base.show(io::IO, ::MIME"text/plain", a::Alignment)
    print(io, "Alignment with ", num_sequences(a), " sequences and ", length(a), " columns")
    for row in eachrow(a.columns)
        print(io, "\n", String(map(present -> present ? '#' : '-', row)))
    end
end
