"""
    contact_boundary(model; tags=nothing, degree)

Helper to build boundary facets for contact integrals.
Returns `(Γ, dΓ, nΓ)`.
"""
function contact_boundary(model; tags=nothing, degree::Integer)
  Γ = isnothing(tags) ? BoundaryTriangulation(model) : BoundaryTriangulation(model, tags=tags)
  dΓ = Measure(Γ, degree)
  nΓ = get_normal_vector(Γ)
  return (; Γ, dΓ, nΓ)
end

"""
    contact_interface(Ω_plus, Ω_minus; degree)

Helper to build interface facets between two triangulations.
Returns `(Γ, dΓ, nΓ)`.
"""
function contact_interface(Ω_plus, Ω_minus; degree::Integer)
  Γ = InterfaceTriangulation(Ω_plus, Ω_minus)
  dΓ = Measure(Γ, degree)
  nΓ = get_normal_vector(Γ)
  return (; Γ, dΓ, nΓ)
end

struct MortarContactGeometry
  Γ_master
  Γ_slave
  dΓ_master
  dΓ_slave
  n_master
  n_slave
  Γmortar
  dΓmortar
  nmortar
end

"""
    MortarOverlapQuadrature

Container for future true overlap integration data on one master/slave facet
pair. The points are intentionally left as generic vectors so the eventual
implementation can choose the Gridap-compatible reference-point type.
"""
struct MortarOverlapQuadrature
  weights::Vector{Float64}
  master_points::Vector
  slave_points::Vector
end

"""
    MortarOverlapPair

Stores one candidate overlap relation between a master facet and a slave facet.
This is the smallest typed unit that future true intersection generation can
extend with overlap-cell maps, quadrature descriptors, or pullback metadata.
"""
struct MortarOverlapPair
  master_cell::Int
  slave_cell::Int
  quadrature::Union{Nothing,MortarOverlapQuadrature}
end

"""
    MortarOverlapData

Stores overlap-generation metadata for a mortar supermesh. The current
`status=:placeholder` path exists to preserve the future API boundary before
true facet-intersection geometry is implemented.
"""
struct MortarOverlapData
  strategy::Symbol
  status::Symbol
  pairs::Vector{MortarOverlapPair}
  master_cells::Vector{Int}
  slave_cells::Vector{Int}
end

struct MortarSupermesh
  geometry::MortarContactGeometry
  mode::Symbol
  Γsuper
  dΓsuper
  nsuper
  overlap::Union{Nothing,MortarOverlapData}
end

struct MortarSupermeshData
  Γsuper
  dΓsuper
  nsuper
  overlap::Union{Nothing,MortarOverlapData}
end

struct OneToManyMortarContactGeometry
  slave
  pairs::Vector{MortarContactGeometry}
end

struct OneToManyMortarSupermesh
  geometry::OneToManyMortarContactGeometry
  mode::Symbol
  pairs::Vector{MortarSupermesh}
end

struct OneToManyMortarSupermeshData
  pairs::Vector{MortarSupermeshData}
end

function validate_overlap_quadrature(quadrature::MortarOverlapQuadrature)
  nweights = length(quadrature.weights)
  length(quadrature.master_points) == nweights ||
    throw(ArgumentError("overlap quadrature master_points must match the number of weights."))
  length(quadrature.slave_points) == nweights ||
    throw(ArgumentError("overlap quadrature slave_points must match the number of weights."))
  return quadrature
end

MortarOverlapQuadrature(; weights::AbstractVector{<:Real}, master_points::AbstractVector, slave_points::AbstractVector) =
  validate_overlap_quadrature(MortarOverlapQuadrature(collect(Float64, weights), collect(master_points), collect(slave_points)))

function MortarOverlapPair(
  master_cell::Integer,
  slave_cell::Integer;
  quadrature=nothing,
)
  typed_quad = isnothing(quadrature) ? nothing : (
    quadrature isa MortarOverlapQuadrature ? quadrature :
    MortarOverlapQuadrature(
      weights=quadrature.weights,
      master_points=quadrature.master_points,
      slave_points=quadrature.slave_points,
    )
  )
  return MortarOverlapPair(Int(master_cell), Int(slave_cell), typed_quad)
end

has_prepared_quadrature(pair::MortarOverlapPair) = !isnothing(pair.quadrature)
has_prepared_quadrature(overlap::MortarOverlapData) = all(has_prepared_quadrature, overlap.pairs)

function validate_overlap_pair(pair::MortarOverlapPair)
  pair.master_cell > 0 || throw(ArgumentError("overlap pair master_cell must be positive."))
  pair.slave_cell > 0 || throw(ArgumentError("overlap pair slave_cell must be positive."))
  isnothing(pair.quadrature) || validate_overlap_quadrature(pair.quadrature)
  return pair
end

function validate_overlap_data(overlap::MortarOverlapData)
  all(pair -> (validate_overlap_pair(pair); true), overlap.pairs)
  if overlap.status == :placeholder
    any(has_prepared_quadrature, overlap.pairs) &&
      throw(ArgumentError("placeholder overlap data must not contain prepared quadrature."))
  elseif overlap.status == :prepared
    has_prepared_quadrature(overlap) ||
      throw(ArgumentError("prepared overlap data requires quadrature on every overlap pair."))
  end
  return overlap
end

function _overlap_pairs_from_cells(master_cells::AbstractVector{<:Integer}, slave_cells::AbstractVector{<:Integer})
  length(master_cells) == length(slave_cells) ||
    throw(ArgumentError("master_cells and slave_cells must have the same length."))
  return MortarOverlapPair[
    MortarOverlapPair(Int(master_cells[i]), Int(slave_cells[i]))
    for i in eachindex(master_cells, slave_cells)
  ]
end

function _coerce_overlap_pair(pair)
  if pair isa MortarOverlapPair
    return pair
  end
  quadrature = get(pair, :quadrature, nothing)
  if isnothing(quadrature) && hasproperty(pair, :weights)
    quadrature = MortarOverlapQuadrature(
      weights=pair.weights,
      master_points=pair.master_points,
      slave_points=pair.slave_points,
    )
  end
  return MortarOverlapPair(pair.master_cell, pair.slave_cell; quadrature=quadrature)
end

function _coerce_overlap_quadrature(quadrature)
  if quadrature isa MortarOverlapQuadrature
    return quadrature
  end
  return MortarOverlapQuadrature(
    weights=quadrature.weights,
    master_points=quadrature.master_points,
    slave_points=quadrature.slave_points,
  )
end

function build_overlap_pairs(
  master_cells::AbstractVector{<:Integer},
  slave_cells::AbstractVector{<:Integer};
  quadrature,
)
  length(master_cells) == length(slave_cells) ||
    throw(ArgumentError("master_cells and slave_cells must have the same length."))
  quadratures = quadrature isa AbstractVector ? quadrature : fill(quadrature, length(master_cells))
  length(quadratures) == length(master_cells) ||
    throw(ArgumentError("quadrature must be a single descriptor or a vector matching the number of overlap pairs."))
  return MortarOverlapPair[
    MortarOverlapPair(master_cells[i], slave_cells[i]; quadrature=_coerce_overlap_quadrature(quadratures[i]))
    for i in eachindex(master_cells, slave_cells)
  ]
end

function prepared_overlap_data(pairs::AbstractVector; strategy::Symbol=:intersection)
  return MortarOverlapData(
    strategy=strategy,
    status=:prepared,
    pairs=MortarOverlapPair[_coerce_overlap_pair(pair) for pair in pairs],
  )
end

function prepared_overlap_data(
  master_cells::AbstractVector{<:Integer},
  slave_cells::AbstractVector{<:Integer};
  quadrature,
  strategy::Symbol=:intersection,
)
  return prepared_overlap_data(build_overlap_pairs(master_cells, slave_cells; quadrature=quadrature); strategy=strategy)
end

function _gauss_legendre_rule(order::Integer)
  if order == 1
    return ([0.0], [2.0])
  elseif order == 2
    a = inv(sqrt(3.0))
    return ([-a, a], [1.0, 1.0])
  elseif order == 3
    a = sqrt(3.0 / 5.0)
    return ([-a, 0.0, a], [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
  end
  throw(ArgumentError("unsupported quadrature_order=$order; supported values are 1, 2, and 3."))
end

function _point_components(x)
  return Tuple(x)
end

function _segment_overlap_quadrature(master_coords, slave_coords; quadrature_order::Integer=2, tol=1.0e-10)
  length(master_coords) == 2 || throw(ArgumentError("master segment must have exactly two vertices."))
  length(slave_coords) == 2 || throw(ArgumentError("slave segment must have exactly two vertices."))

  p1 = _point_components(master_coords[1])
  p2 = _point_components(master_coords[2])
  q1 = _point_components(slave_coords[1])
  q2 = _point_components(slave_coords[2])
  length(p1) == 2 || throw(ArgumentError("planar segment overlap is only implemented for 2D points."))
  length(p2) == 2 || throw(ArgumentError("planar segment overlap is only implemented for 2D points."))
  length(q1) == 2 || throw(ArgumentError("planar segment overlap is only implemented for 2D points."))
  length(q2) == 2 || throw(ArgumentError("planar segment overlap is only implemented for 2D points."))

  tm = (p2[1] - p1[1], p2[2] - p1[2])
  ts = (q2[1] - q1[1], q2[2] - q1[2])
  Lm = hypot(tm[1], tm[2])
  Ls = hypot(ts[1], ts[2])
  (Lm > tol && Ls > tol) || return nothing

  cross_ms = tm[1] * ts[2] - tm[2] * ts[1]
  abs(cross_ms) <= tol * Lm * Ls || return nothing

  qp = (q1[1] - p1[1], q1[2] - p1[2])
  abs(tm[1] * qp[2] - tm[2] * qp[1]) <= tol * Lm || return nothing

  e = (tm[1] / Lm, tm[2] / Lm)
  a0 = qp[1] * e[1] + qp[2] * e[2]
  b0 = (q2[1] - p1[1]) * e[1] + (q2[2] - p1[2]) * e[2]
  smin = max(0.0, min(a0, b0))
  smax = min(Lm, max(a0, b0))
  Lover = smax - smin
  Lover > tol || return nothing

  slave_scale = b0 - a0
  abs(slave_scale) > tol || return nothing

  ξhat, what = _gauss_legendre_rule(quadrature_order)
  half = Lover / 2.0
  center = (smin + smax) / 2.0
  weights = Vector{Float64}(undef, length(what))
  master_points = Vector{NTuple{1,Float64}}(undef, length(what))
  slave_points = Vector{NTuple{1,Float64}}(undef, length(what))
  for i in eachindex(what)
    s = center + half * ξhat[i]
    ξm = s / Lm
    ξs = (s - a0) / slave_scale
    weights[i] = half * what[i]
    master_points[i] = (ξm,)
    slave_points[i] = (ξs,)
  end
  return MortarOverlapQuadrature(weights=weights, master_points=master_points, slave_points=slave_points)
end

function planar_segment_overlap_pairs(
  geo::MortarContactGeometry;
  quadrature_order::Integer=2,
  tol=1.0e-10,
)
  master_coords = get_cell_coordinates(geo.Γ_master)
  slave_coords = get_cell_coordinates(geo.Γ_slave)
  pairs = MortarOverlapPair[]
  for master_cell in 1:num_cells(geo.Γ_master)
    for slave_cell in 1:num_cells(geo.Γ_slave)
      quadrature = _segment_overlap_quadrature(master_coords[master_cell], slave_coords[slave_cell]; quadrature_order=quadrature_order, tol=tol)
      isnothing(quadrature) && continue
      push!(pairs, MortarOverlapPair(master_cell, slave_cell; quadrature=quadrature))
    end
  end
  return pairs
end

function planar_segment_supermesh_data(
  geo::MortarContactGeometry;
  quadrature_order::Integer=2,
  tol=1.0e-10,
  strategy::Symbol=:intersection,
  Γsuper=geo.Γmortar,
  dΓsuper=geo.dΓmortar,
  nsuper=geo.nmortar,
)
  pairs = planar_segment_overlap_pairs(geo; quadrature_order=quadrature_order, tol=tol)
  return prepared_supermesh_data(geo, pairs; strategy=strategy, Γsuper=Γsuper, dΓsuper=dΓsuper, nsuper=nsuper)
end

function MortarOverlapData(;
  strategy::Symbol,
  status::Symbol=:placeholder,
  pairs::AbstractVector{MortarOverlapPair}=MortarOverlapPair[],
  master_cells::AbstractVector{<:Integer}=Int[],
  slave_cells::AbstractVector{<:Integer}=Int[],
)
  typed_pairs = isempty(pairs) ? _overlap_pairs_from_cells(master_cells, slave_cells) : collect(pairs)
  masters = isempty(master_cells) ? [pair.master_cell for pair in typed_pairs] : collect(Int, master_cells)
  slaves = isempty(slave_cells) ? [pair.slave_cell for pair in typed_pairs] : collect(Int, slave_cells)
  length(typed_pairs) == length(masters) == length(slaves) ||
    throw(ArgumentError("pairs, master_cells, and slave_cells must describe the same number of overlaps."))
  for i in eachindex(typed_pairs)
    typed_pairs[i].master_cell == masters[i] ||
      throw(ArgumentError("pairs[$i].master_cell does not match master_cells[$i]."))
    typed_pairs[i].slave_cell == slaves[i] ||
      throw(ArgumentError("pairs[$i].slave_cell does not match slave_cells[$i]."))
  end
  return validate_overlap_data(MortarOverlapData(strategy, status, typed_pairs, masters, slaves))
end

MortarSupermesh(geometry::MortarContactGeometry, mode::Symbol, Γsuper, dΓsuper, nsuper) =
  MortarSupermesh(geometry, mode, Γsuper, dΓsuper, nsuper, nothing)

MortarSupermeshData(Γsuper, dΓsuper, nsuper) =
  MortarSupermeshData(Γsuper, dΓsuper, nsuper, nothing)

function _placeholder_intersection_overlap(geo::MortarContactGeometry)
  npairs = min(num_cells(geo.Γ_master), num_cells(geo.Γ_slave))
  return MortarOverlapData(
    strategy=:intersection,
    status=:placeholder,
    master_cells=1:npairs,
    slave_cells=1:npairs,
  )
end

function _generate_pair_supermesh_data(geo::MortarContactGeometry, strategy::Symbol)
  if strategy == :slave_fallback
    return MortarSupermeshData(geo.Γ_slave, geo.dΓ_slave, geo.n_slave)
  elseif strategy == :master_fallback
    return MortarSupermeshData(geo.Γ_master, geo.dΓ_master, geo.n_master)
  elseif strategy == :mortar_side
    return MortarSupermeshData(geo.Γmortar, geo.dΓmortar, geo.nmortar)
  elseif strategy == :intersection
    overlap = _placeholder_intersection_overlap(geo)
    return MortarSupermeshData(geo.Γmortar, geo.dΓmortar, geo.nmortar, overlap)
  end
  throw(ArgumentError("unsupported overlap generation strategy $strategy"))
end

"""
    mortar_contact_geometry(master_model, slave_model; master_tags=nothing, slave_tags=nothing, degree)

Builds an explicit master/slave contact geometry container. At the current
scaffold level, the mortar integration geometry is taken from the slave side,
which gives a stable API for later nonmatching-interface extensions.
"""
function mortar_contact_geometry(master_model, slave_model; master_tags=nothing, slave_tags=nothing, degree::Integer)
  master = contact_boundary(master_model; tags=master_tags, degree=degree)
  slave = contact_boundary(slave_model; tags=slave_tags, degree=degree)
  return MortarContactGeometry(
    master.Γ,
    slave.Γ,
    master.dΓ,
    slave.dΓ,
    master.nΓ,
    slave.nΓ,
    slave.Γ,
    slave.dΓ,
    slave.nΓ,
  )
end

"""
    mortar_contact_geometry(master_models, slave_model; master_tags=nothing, slave_tags=nothing, degree)

Builds a one-to-many mortar contact geometry container by creating one
explicit master/slave geometry per master body, all sharing the same
slave-side integration geometry.
"""
function mortar_contact_geometry(master_models::AbstractVector, slave_model; master_tags=nothing, slave_tags=nothing, degree::Integer)
  tags = isnothing(master_tags) ? fill(nothing, length(master_models)) : collect(master_tags)
  length(tags) == length(master_models) ||
    throw(ArgumentError("master_tags must match the number of master models."))
  pairs = MortarContactGeometry[
    mortar_contact_geometry(master_model, slave_model; master_tags=tag, slave_tags=slave_tags, degree=degree)
    for (master_model, tag) in zip(master_models, tags)
  ]
  return OneToManyMortarContactGeometry(slave_model, pairs)
end

"""
    mortar_supermesh(geo::MortarContactGeometry; mode=:slave_fallback)

Builds a mortar supermesh container.

- `mode=:slave_fallback` reuses the slave-side mortar geometry
- `mode=:custom` accepts explicit `Γsuper`, `dΓsuper`, `nsuper`
"""
function mortar_supermesh(
  geo::MortarContactGeometry;
  mode::Symbol=:slave_fallback,
  Γsuper=nothing,
  dΓsuper=nothing,
  nsuper=nothing,
)
  if mode == :slave_fallback
    return MortarSupermesh(geo, mode, geo.Γmortar, geo.dΓmortar, geo.nmortar)
  elseif mode == :custom
    isnothing(Γsuper) && throw(ArgumentError("Γsuper is required for mode=:custom"))
    isnothing(dΓsuper) && throw(ArgumentError("dΓsuper is required for mode=:custom"))
    isnothing(nsuper) && throw(ArgumentError("nsuper is required for mode=:custom"))
    return MortarSupermesh(geo, mode, Γsuper, dΓsuper, nsuper)
  end
  throw(ArgumentError("unsupported supermesh mode $mode"))
end

"""
    mortar_supermesh_data(Γsuper, dΓsuper, nsuper)

Builds a typed container for explicit supermesh overlap data. This is the
expected handoff object for future true supermesh generation code.
"""
function mortar_supermesh_data(Γsuper, dΓsuper, nsuper; overlap=nothing)
  return MortarSupermeshData(Γsuper, dΓsuper, nsuper, overlap)
end

function prepared_supermesh_data(
  geo::MortarContactGeometry,
  pairs::AbstractVector;
  strategy::Symbol=:intersection,
  Γsuper=geo.Γmortar,
  dΓsuper=geo.dΓmortar,
  nsuper=geo.nmortar,
)
  overlap = prepared_overlap_data(pairs; strategy=strategy)
  return MortarSupermeshData(Γsuper, dΓsuper, nsuper, overlap)
end

function prepared_supermesh_data(
  geo::MortarContactGeometry,
  master_cells::AbstractVector{<:Integer},
  slave_cells::AbstractVector{<:Integer};
  quadrature,
  strategy::Symbol=:intersection,
  Γsuper=geo.Γmortar,
  dΓsuper=geo.dΓmortar,
  nsuper=geo.nmortar,
)
  overlap = prepared_overlap_data(master_cells, slave_cells; quadrature=quadrature, strategy=strategy)
  return MortarSupermeshData(Γsuper, dΓsuper, nsuper, overlap)
end

"""
    mortar_supermesh_data(geo::MortarContactGeometry; strategy=:slave_fallback)

Generates overlap-data scaffolding from an existing pair geometry. Current
strategies are fallback-based and meant to define the API boundary for a
future true overlap generator. `strategy=:intersection` currently returns
placeholder overlap metadata while still reusing the mortar-side geometry.
"""
function mortar_supermesh_data(geo::MortarContactGeometry; strategy::Symbol=:slave_fallback)
  return _generate_pair_supermesh_data(geo, strategy)
end

"""
    mortar_supermesh(geo::MortarContactGeometry, data::MortarSupermeshData)

Builds a custom mortar supermesh from explicit overlap data.
"""
function mortar_supermesh(geo::MortarContactGeometry, data::MortarSupermeshData)
  return MortarSupermesh(geo, :custom, data.Γsuper, data.dΓsuper, data.nsuper, data.overlap)
end

"""
    mortar_supermesh(geo::OneToManyMortarContactGeometry; mode=:slave_fallback)

Builds one supermesh per master/slave pair and returns them as a single
one-to-many container.
"""
function mortar_supermesh(
  geo::OneToManyMortarContactGeometry;
  mode::Symbol=:slave_fallback,
  Γsuper=nothing,
  dΓsuper=nothing,
  nsuper=nothing,
)
  if mode == :slave_fallback
    pairs = MortarSupermesh[mortar_supermesh(pair; mode=mode) for pair in geo.pairs]
  elseif mode == :custom
    isnothing(Γsuper) && throw(ArgumentError("Γsuper is required for mode=:custom"))
    isnothing(dΓsuper) && throw(ArgumentError("dΓsuper is required for mode=:custom"))
    isnothing(nsuper) && throw(ArgumentError("nsuper is required for mode=:custom"))
    length(Γsuper) == length(geo.pairs) || throw(ArgumentError("Γsuper must match the number of geometry pairs."))
    length(dΓsuper) == length(geo.pairs) || throw(ArgumentError("dΓsuper must match the number of geometry pairs."))
    length(nsuper) == length(geo.pairs) || throw(ArgumentError("nsuper must match the number of geometry pairs."))
    pairs = MortarSupermesh[
      mortar_supermesh(geo.pairs[i]; mode=mode, Γsuper=Γsuper[i], dΓsuper=dΓsuper[i], nsuper=nsuper[i])
      for i in eachindex(geo.pairs)
    ]
  else
    throw(ArgumentError("unsupported supermesh mode $mode"))
  end
  return OneToManyMortarSupermesh(geo, mode, pairs)
end

"""
    mortar_supermesh_data(pairs::AbstractVector)

Builds a one-to-many supermesh data bundle from explicit pairwise overlap
descriptors. Each entry may be a `MortarSupermeshData` or a named tuple with
`Γsuper`, `dΓsuper`, `nsuper`.
"""
function mortar_supermesh_data(pairs::AbstractVector)
  data = MortarSupermeshData[
    pair isa MortarSupermeshData ? pair : MortarSupermeshData(pair.Γsuper, pair.dΓsuper, pair.nsuper, get(pair, :overlap, nothing))
    for pair in pairs
  ]
  return OneToManyMortarSupermeshData(data)
end

"""
    mortar_supermesh_data(geo::OneToManyMortarContactGeometry; strategy=:slave_fallback)

Generates one overlap-data descriptor per pair from an existing one-to-many
geometry bundle.
"""
function mortar_supermesh_data(geo::OneToManyMortarContactGeometry; strategy::Symbol=:slave_fallback)
  return OneToManyMortarSupermeshData([
    _generate_pair_supermesh_data(pair, strategy) for pair in geo.pairs
  ])
end

function prepared_supermesh_data(
  geo::OneToManyMortarContactGeometry,
  pair_sets::AbstractVector;
  strategy::Symbol=:intersection,
  Γsuper=[pair.Γmortar for pair in geo.pairs],
  dΓsuper=[pair.dΓmortar for pair in geo.pairs],
  nsuper=[pair.nmortar for pair in geo.pairs],
)
  npairs = length(geo.pairs)
  length(pair_sets) == npairs || throw(ArgumentError("pair_sets must match the number of geometry pairs."))
  length(Γsuper) == npairs || throw(ArgumentError("Γsuper must match the number of geometry pairs."))
  length(dΓsuper) == npairs || throw(ArgumentError("dΓsuper must match the number of geometry pairs."))
  length(nsuper) == npairs || throw(ArgumentError("nsuper must match the number of geometry pairs."))
  return OneToManyMortarSupermeshData([
    prepared_supermesh_data(
      geo.pairs[i],
      pair_sets[i];
      strategy=strategy,
      Γsuper=Γsuper[i],
      dΓsuper=dΓsuper[i],
      nsuper=nsuper[i],
    )
    for i in eachindex(geo.pairs)
  ])
end

function prepared_supermesh_data(
  geo::OneToManyMortarContactGeometry,
  master_cells_sets::AbstractVector,
  slave_cells_sets::AbstractVector;
  quadrature,
  strategy::Symbol=:intersection,
  Γsuper=[pair.Γmortar for pair in geo.pairs],
  dΓsuper=[pair.dΓmortar for pair in geo.pairs],
  nsuper=[pair.nmortar for pair in geo.pairs],
)
  npairs = length(geo.pairs)
  length(master_cells_sets) == npairs || throw(ArgumentError("master_cells_sets must match the number of geometry pairs."))
  length(slave_cells_sets) == npairs || throw(ArgumentError("slave_cells_sets must match the number of geometry pairs."))
  quadratures = quadrature isa AbstractVector ? quadrature : fill(quadrature, npairs)
  length(quadratures) == npairs || throw(ArgumentError("quadrature must be a single descriptor or a vector matching the number of geometry pairs."))
  return OneToManyMortarSupermeshData([
    prepared_supermesh_data(
      geo.pairs[i],
      master_cells_sets[i],
      slave_cells_sets[i];
      quadrature=quadratures[i],
      strategy=strategy,
      Γsuper=Γsuper[i],
      dΓsuper=dΓsuper[i],
      nsuper=nsuper[i],
    )
    for i in eachindex(geo.pairs)
  ])
end

function planar_segment_overlap_pairs(
  geo::OneToManyMortarContactGeometry;
  quadrature_order::Integer=2,
  tol=1.0e-10,
)
  return [
    planar_segment_overlap_pairs(pair; quadrature_order=quadrature_order, tol=tol)
    for pair in geo.pairs
  ]
end

function planar_segment_supermesh_data(
  geo::OneToManyMortarContactGeometry;
  quadrature_order::Integer=2,
  tol=1.0e-10,
  strategy::Symbol=:intersection,
  Γsuper=[pair.Γmortar for pair in geo.pairs],
  dΓsuper=[pair.dΓmortar for pair in geo.pairs],
  nsuper=[pair.nmortar for pair in geo.pairs],
)
  pair_sets = planar_segment_overlap_pairs(geo; quadrature_order=quadrature_order, tol=tol)
  return prepared_supermesh_data(
    geo,
    pair_sets;
    strategy=strategy,
    Γsuper=Γsuper,
    dΓsuper=dΓsuper,
    nsuper=nsuper,
  )
end

"""
    mortar_supermesh(geo::OneToManyMortarContactGeometry, data::OneToManyMortarSupermeshData)

Builds a one-to-many custom mortar supermesh bundle from explicit overlap
data for each pair.
"""
function mortar_supermesh(geo::OneToManyMortarContactGeometry, data::OneToManyMortarSupermeshData)
  length(data.pairs) == length(geo.pairs) ||
    throw(ArgumentError("supermesh data must match the number of geometry pairs."))
  pairs = MortarSupermesh[
    mortar_supermesh(geo.pairs[i], data.pairs[i]) for i in eachindex(geo.pairs)
  ]
  return OneToManyMortarSupermesh(geo, :custom, pairs)
end
