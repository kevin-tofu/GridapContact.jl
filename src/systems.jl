struct ContactOperators
  family::Symbol
  Kuu::BlockMatrix
  ru::BlockVector
  Kcon::Union{Nothing, NamedTuple}
end

struct ContactBodySpace
  name::Symbol
  U
  V
end

struct PenaltyContactPairSpec
  master::ContactBodySpace
  Γ
  dΓ
  g
end

function PenaltyContactPairSpec(master::ContactBodySpace, Γ, dΓ; g=0.0)
  return PenaltyContactPairSpec(master, Γ, dΓ, g)
end

struct ConstraintContactPairSpec
  master::ContactBodySpace
  multiplier::Symbol
  M
  N
  Γ
  dΓ
  g
end

function ConstraintContactPairSpec(master::ContactBodySpace, multiplier::Symbol, M, N, Γ, dΓ; g=0.0)
  return ConstraintContactPairSpec(master, multiplier, M, N, Γ, dΓ, g)
end

struct OneToManyContactPair
  master::Symbol
  ops::ContactOperators
  multiplier::Union{Nothing, Symbol}
end

function OneToManyContactPair(master::Symbol, ops::ContactOperators; multiplier::Union{Nothing, Symbol}=nothing)
  ops.family == :constraint && isnothing(multiplier) &&
    throw(ArgumentError("constraint contact requires a multiplier block"))
  return OneToManyContactPair(master, ops, multiplier)
end

struct OneToManyContact
  slave::Symbol
  pairs::Vector{OneToManyContactPair}
end

function _zero_like_matrix(A::AbstractMatrix)
  return spzeros(size(A, 1), size(A, 2))
end

function _zero_like_vector(v::AbstractVector)
  return zeros(eltype(v), length(v))
end

function zero_contact_operators(ops::ContactOperators)
  K = ops.Kuu.blocks
  r = ops.ru.blocks
  Kuu = block_matrix(
    (_zero_like_matrix(K[1, 1]), _zero_like_matrix(K[1, 2])),
    (_zero_like_matrix(K[2, 1]), _zero_like_matrix(K[2, 2])),
  )
  ru = block_vector(_zero_like_vector(r[1]), _zero_like_vector(r[2]))
  if isnothing(ops.Kcon)
    return ContactOperators(ops.family, Kuu, ru, nothing)
  end
  con = ops.Kcon
  Kcon = (
    Kmλ=_zero_like_matrix(con.Kmλ),
    Ksλ=_zero_like_matrix(con.Ksλ),
    Kλm=_zero_like_matrix(con.Kλm),
    Kλs=_zero_like_matrix(con.Kλs),
    Kλλ=_zero_like_matrix(con.Kλλ),
    rλ=_zero_like_vector(con.rλ),
  )
  return ContactOperators(ops.family, Kuu, ru, Kcon)
end

"""
    filter_one_to_many_contact(contact::OneToManyContact, winners)

Builds a pair-filtered one-to-many contact bundle from a winner index vector.
Pairs with no winning multiplier dofs are zeroed out entirely. This is a
pair-level KKT scaffold, not a dof-exact masking of primal operators.
"""
function filter_one_to_many_contact(contact::OneToManyContact, winners::AbstractVector{<:Integer})
  filtered = OneToManyContactPair[]
  for (i, pair) in Base.pairs(contact.pairs)
    active = any(winners .== i)
    ops = active ? pair.ops : zero_contact_operators(pair.ops)
    push!(filtered, OneToManyContactPair(pair.master, ops; multiplier=pair.multiplier))
  end
  return OneToManyContact(contact.slave, filtered)
end

function filter_one_to_many_contact(contact::OneToManyContact, resolution::NamedTuple)
  haskey(resolution, :winners) || throw(ArgumentError("resolution must contain winners."))
  return filter_one_to_many_contact(contact, resolution.winners)
end

function assemble_one_to_many_contact(
  a::NitscheAssembler,
  slave::ContactBodySpace,
  masters::AbstractVector{<:PenaltyContactPairSpec},
)
  pairs = OneToManyContactPair[]
  for item in masters
    ops = assemble_contact_penalty_operators(
      a,
      item.master.U,
      item.master.V,
      slave.U,
      slave.V,
      item.Γ,
      item.dΓ;
      g=item.g,
    )
    push!(pairs, OneToManyContactPair(item.master.name, ops))
  end
  return OneToManyContact(slave.name, pairs)
end

function assemble_one_to_many_contact(
  a::MortarAssembler,
  slave::ContactBodySpace,
  masters::AbstractVector{<:ConstraintContactPairSpec},
)
  pairs = OneToManyContactPair[]
  for item in masters
    ops = assemble_contact_constraint_operators(
      a,
      item.master.U,
      item.master.V,
      slave.U,
      slave.V,
      item.M,
      item.N,
      item.Γ,
      item.dΓ;
      g=item.g,
    )
    push!(pairs, OneToManyContactPair(item.master.name, ops; multiplier=item.multiplier))
  end
  return OneToManyContact(slave.name, pairs)
end

function penalty_contact_operators(Kmm, Kms, Ksm, Kss; rm=nothing, rs=nothing)
  rm_vec = isnothing(rm) ? zeros(size(Kmm, 1)) : rm
  rs_vec = isnothing(rs) ? zeros(size(Kss, 1)) : rs
  return ContactOperators(
    :penalty,
    block_matrix((Kmm, Kms), (Ksm, Kss)),
    block_vector(rm_vec, rs_vec),
    nothing,
  )
end

function constraint_contact_operators(Kmm, Kms, Ksm, Kss, Kmλ, Ksλ, Kλm, Kλs, Kλλ; rm=nothing, rs=nothing, rλ=nothing)
  rm_vec = isnothing(rm) ? zeros(size(Kmm, 1)) : rm
  rs_vec = isnothing(rs) ? zeros(size(Kss, 1)) : rs
  rλ_vec = isnothing(rλ) ? zeros(size(Kλλ, 1)) : rλ
  return ContactOperators(
    :constraint,
    block_matrix((Kmm, Kms), (Ksm, Kss)),
    block_vector(rm_vec, rs_vec),
    (; Kmλ, Ksλ, Kλm, Kλs, Kλλ, rλ=rλ_vec),
  )
end

function assemble_contact_penalty_operators(a::NitscheAssembler, U_master, V_master, U_slave, V_slave, Γ, dΓ; g=0.0)
  K = assemble_contact_blocks(a, U_master, V_master, U_slave, V_slave, Γ, dΓ)
  r = assemble_contact_block_vector(a, V_master, V_slave, Γ, dΓ, g)
  return penalty_contact_operators(K.K11, K.K12, K.K21, K.K22; rm=r.b1, rs=r.b2)
end

function assemble_contact_constraint_operators(a::MortarAssembler, U_master, V_master, U_slave, V_slave, M, N, Γ, dΓ; g=0.0)
  η = a.params.penalty
  ηΓ = CellField(η ./ get_array(∫(1) * dΓ), Γ)

  # Augmented primal block from η/2 * ||u_slave - u_master - g||².
  Kmm = assemble_matrix((u, v) -> ∫(ηΓ * u * v) * dΓ, U_master, V_master)
  Kms = assemble_matrix((u, v) -> ∫(-(ηΓ) * u * v) * dΓ, U_slave, V_master)
  Ksm = assemble_matrix((u, v) -> ∫(-(ηΓ) * u * v) * dΓ, U_master, V_slave)
  Kss = assemble_matrix((u, v) -> ∫(ηΓ * u * v) * dΓ, U_slave, V_slave)

  # Constraint block for jump u_slave - u_master - g.
  Kmλ = assemble_matrix((λ, v) -> ∫(-λ * v) * dΓ, M, V_master)
  Ksλ = assemble_matrix((λ, v) -> ∫(λ * v) * dΓ, M, V_slave)
  Kλm = assemble_matrix((u, μ) -> ∫(-μ * u) * dΓ, U_master, N)
  Kλs = assemble_matrix((u, μ) -> ∫(μ * u) * dΓ, U_slave, N)
  Kλλ = spzeros(num_free_dofs(N), num_free_dofs(M))

  if g == 0.0
    rm = zeros(num_free_dofs(V_master))
    rs = zeros(num_free_dofs(V_slave))
    rλ = zeros(num_free_dofs(N))
  else
    rm = assemble_vector(v -> ∫(ηΓ * g * v) * dΓ, V_master)
    rs = assemble_vector(v -> ∫(-(ηΓ) * g * v) * dΓ, V_slave)
    rλ = -assemble_vector(μ -> ∫(g * μ) * dΓ, N)
  end
  return constraint_contact_operators(Kmm, Kms, Ksm, Kss, Kmλ, Ksλ, Kλm, Kλs, Kλλ; rm=rm, rs=rs, rλ=rλ)
end

mutable struct CoupledSystemBuilder
  order::Vector{Symbol}
  sizes::Dict{Symbol,Int}
  structural_blocks::Dict{Tuple{Symbol,Symbol},AbstractMatrix}
  structural_rhs::Dict{Symbol,AbstractVector}
  contacts::Vector{NamedTuple}
end

CoupledSystemBuilder() = CoupledSystemBuilder(Symbol[], Dict{Symbol,Int}(), Dict{Tuple{Symbol,Symbol},AbstractMatrix}(), Dict{Symbol,AbstractVector}(), NamedTuple[])

function register_block!(builder::CoupledSystemBuilder, name::Symbol, ndofs::Integer)
  haskey(builder.sizes, name) && throw(ArgumentError("block $name is already registered"))
  push!(builder.order, name)
  builder.sizes[name] = ndofs
  return builder
end

function add_structural_block!(builder::CoupledSystemBuilder, row::Symbol, col::Symbol, K::AbstractMatrix)
  haskey(builder.sizes, row) || throw(ArgumentError("block $row is not registered"))
  haskey(builder.sizes, col) || throw(ArgumentError("block $col is not registered"))
  size(K, 1) == builder.sizes[row] || throw(ArgumentError("row size mismatch for $row"))
  size(K, 2) == builder.sizes[col] || throw(ArgumentError("column size mismatch for $col"))
  builder.structural_blocks[(row, col)] = K
  return builder
end

function add_structural_rhs!(builder::CoupledSystemBuilder, name::Symbol, r::AbstractVector)
  haskey(builder.sizes, name) || throw(ArgumentError("block $name is not registered"))
  length(r) == builder.sizes[name] || throw(ArgumentError("rhs size mismatch for $name"))
  builder.structural_rhs[name] = r
  return builder
end

function add_contact!(builder::CoupledSystemBuilder, ops::ContactOperators; master::Symbol, slave::Symbol, multiplier::Union{Nothing,Symbol}=nothing)
  haskey(builder.sizes, master) || throw(ArgumentError("block $master is not registered"))
  haskey(builder.sizes, slave) || throw(ArgumentError("block $slave is not registered"))
  if ops.family == :constraint
    isnothing(multiplier) && throw(ArgumentError("constraint contact requires a multiplier block"))
    haskey(builder.sizes, multiplier) || throw(ArgumentError("block $multiplier is not registered"))
  end
  push!(builder.contacts, (; ops, master, slave, multiplier))
  return builder
end

function add_contact!(builder::CoupledSystemBuilder, spec::OneToManyContact)
  for pair in spec.pairs
    add_contact!(builder, pair.ops; master=pair.master, slave=spec.slave, multiplier=pair.multiplier)
  end
  return builder
end

function _zero_block(builder::CoupledSystemBuilder, row::Symbol, col::Symbol)
  return spzeros(builder.sizes[row], builder.sizes[col])
end

function _zero_rhs(builder::CoupledSystemBuilder, name::Symbol)
  return zeros(builder.sizes[name])
end

function _accumulate_block!(blocks, key, value)
  blocks[key] = haskey(blocks, key) ? blocks[key] + value : value
end

function _accumulate_rhs!(rhs, key, value)
  rhs[key] = haskey(rhs, key) ? rhs[key] + value : value
end

function build_system(builder::CoupledSystemBuilder)
  blocks = Dict{Tuple{Symbol,Symbol},AbstractMatrix}()
  rhs = Dict{Symbol,AbstractVector}()

  for row in builder.order, col in builder.order
    if haskey(builder.structural_blocks, (row, col))
      blocks[(row, col)] = builder.structural_blocks[(row, col)]
    else
      blocks[(row, col)] = _zero_block(builder, row, col)
    end
  end
  for name in builder.order
    rhs[name] = haskey(builder.structural_rhs, name) ? builder.structural_rhs[name] : _zero_rhs(builder, name)
  end

  for item in builder.contacts
    ops = item.ops
    K = ops.Kuu.blocks
    r = ops.ru.blocks
    _accumulate_block!(blocks, (item.master, item.master), K[1, 1])
    _accumulate_block!(blocks, (item.master, item.slave), K[1, 2])
    _accumulate_block!(blocks, (item.slave, item.master), K[2, 1])
    _accumulate_block!(blocks, (item.slave, item.slave), K[2, 2])
    _accumulate_rhs!(rhs, item.master, r[1])
    _accumulate_rhs!(rhs, item.slave, r[2])

    if ops.family == :constraint
      con = ops.Kcon
      λ = item.multiplier
      _accumulate_block!(blocks, (item.master, λ), con.Kmλ)
      _accumulate_block!(blocks, (item.slave, λ), con.Ksλ)
      _accumulate_block!(blocks, (λ, item.master), con.Kλm)
      _accumulate_block!(blocks, (λ, item.slave), con.Kλs)
      _accumulate_block!(blocks, (λ, λ), con.Kλλ)
      _accumulate_rhs!(rhs, λ, con.rλ)
    end
  end

  mat = block_matrix(Tuple(Tuple(blocks[(row, col)] for col in builder.order) for row in builder.order)...)
  vec = block_vector(Tuple(rhs[name] for name in builder.order)...)
  return (; K=assemble_blocks(mat), rhs=assemble_blocks(vec), order=copy(builder.order), sizes=copy(builder.sizes))
end

function _block_offsets(order, sizes)
  offsets = Dict{Symbol,UnitRange{Int}}()
  first = 1
  for name in order
    last = first + sizes[name] - 1
    offsets[name] = first:last
    first = last + 1
  end
  return offsets
end

function solve_system(system; dirichlet=Dict{Symbol,Tuple{AbstractVector{<:Integer},AbstractVector}}())
  K = Matrix(system.K)
  rhs = copy(system.rhs)
  offsets = _block_offsets(system.order, system.sizes)

  fixed = Int[]
  values = Float64[]
  for (name, pair) in dirichlet
    haskey(offsets, name) || throw(ArgumentError("unknown block $name in dirichlet data"))
    dofs, vals = pair
    length(dofs) == length(vals) || throw(ArgumentError("Dirichlet dofs/vals length mismatch for $name"))
    for (dof, val) in zip(dofs, vals)
      push!(fixed, first(offsets[name]) + dof - 1)
      push!(values, val)
    end
  end

  n = size(K, 1)
  u = zeros(eltype(rhs), n)
  if !isempty(fixed)
    u[fixed] .= values
    rhs .-= K * u
    free = setdiff(1:n, fixed)
    u[free] = K[free, free] \ rhs[free]
  else
    u = K \ rhs
  end
  return (; u, offsets)
end

function split_solution(solution)
  return Dict(name => solution.u[solution.offsets[name]] for name in keys(solution.offsets))
end

function build_and_solve(builder::CoupledSystemBuilder; dirichlet=Dict{Symbol,Tuple{AbstractVector{<:Integer},AbstractVector}}())
  system = build_system(builder)
  solution = solve_system(system; dirichlet=dirichlet)
  return merge(system, solution, (; blocks=split_solution(solution)))
end
