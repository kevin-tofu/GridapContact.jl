struct BlockMatrix
  blocks::Matrix{AbstractMatrix}
  row_sizes::Vector{Int}
  col_sizes::Vector{Int}
end

struct BlockVector
  blocks::Vector{AbstractVector}
  sizes::Vector{Int}
end

function _validate_block_rows(blocks::Matrix{<:AbstractMatrix})
  row_sizes = Int[]
  for i in axes(blocks, 1)
    sizes = unique(size(blocks[i, j], 1) for j in axes(blocks, 2))
    length(sizes) == 1 || throw(ArgumentError("block row $i has inconsistent row sizes: $(collect(sizes))"))
    push!(row_sizes, first(sizes))
  end
  return row_sizes
end

function _validate_block_cols(blocks::Matrix{<:AbstractMatrix})
  col_sizes = Int[]
  for j in axes(blocks, 2)
    sizes = unique(size(blocks[i, j], 2) for i in axes(blocks, 1))
    length(sizes) == 1 || throw(ArgumentError("block column $j has inconsistent column sizes: $(collect(sizes))"))
    push!(col_sizes, first(sizes))
  end
  return col_sizes
end

function block_matrix(blocks::Matrix{<:AbstractMatrix})
  row_sizes = _validate_block_rows(blocks)
  col_sizes = _validate_block_cols(blocks)
  return BlockMatrix(AbstractMatrix[blocks[i, j] for i in axes(blocks, 1), j in axes(blocks, 2)], row_sizes, col_sizes)
end

function block_matrix(block_rows::Vararg{Tuple{Vararg{AbstractMatrix}}})
  nrows = length(block_rows)
  ncols = length(first(block_rows))
  all(length(row) == ncols for row in block_rows) ||
    throw(ArgumentError("all block rows must have the same number of columns"))
  blocks = Matrix{AbstractMatrix}(undef, nrows, ncols)
  for i in 1:nrows, j in 1:ncols
    blocks[i, j] = block_rows[i][j]
  end
  return block_matrix(blocks)
end

function block_vector(blocks::Vector{<:AbstractVector})
  sizes = [length(block) for block in blocks]
  return BlockVector(AbstractVector[blocks[i] for i in eachindex(blocks)], sizes)
end

block_vector(blocks::AbstractVector...) = block_vector(AbstractVector[blocks...])

block_sizes(A::BlockMatrix) = (copy(A.row_sizes), copy(A.col_sizes))
block_sizes(b::BlockVector) = copy(b.sizes)

function _offsets(sizes::AbstractVector{<:Integer})
  offsets = Vector{Int}(undef, length(sizes) + 1)
  offsets[1] = 1
  for i in eachindex(sizes)
    offsets[i + 1] = offsets[i] + sizes[i]
  end
  return offsets
end

function block_ranges(A::BlockMatrix)
  row_offsets = _offsets(A.row_sizes)
  col_offsets = _offsets(A.col_sizes)
  row_ranges = [row_offsets[i]:(row_offsets[i + 1] - 1) for i in eachindex(A.row_sizes)]
  col_ranges = [col_offsets[j]:(col_offsets[j + 1] - 1) for j in eachindex(A.col_sizes)]
  return (; rows=row_ranges, cols=col_ranges)
end

function block_ranges(b::BlockVector)
  offsets = _offsets(b.sizes)
  return [offsets[i]:(offsets[i + 1] - 1) for i in eachindex(b.sizes)]
end

function assemble_blocks(A::BlockMatrix)
  sparse_blocks = [sparse(block) for block in A.blocks]
  row_mats = [reduce(hcat, sparse_blocks[i, :]) for i in axes(sparse_blocks, 1)]
  return reduce(vcat, row_mats)
end

function assemble_blocks(b::BlockVector)
  T = mapreduce(eltype, promote_type, b.blocks)
  out = Vector{T}(undef, sum(b.sizes))
  ranges = block_ranges(b)
  for (range, block) in zip(ranges, b.blocks)
    out[range] .= block
  end
  return out
end
