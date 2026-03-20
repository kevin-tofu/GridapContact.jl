Base.@kwdef struct MortarParams{T}
  penalty::T
  dual_order::Int = 0
end

struct MortarAssembler{T} <: AbstractContactAssembler
  params::MortarParams{T}
end

MortarAssembler(; penalty::T, dual_order::Int=0) where {T<:Real} =
  MortarAssembler(MortarParams{T}(penalty=penalty, dual_order=dual_order))

function _mortar_penalty_cf(a::MortarAssembler, Γ, dΓ)
  η = a.params.penalty
  ηΓ = CellField(η ./ get_array(∫(1) * dΓ), Γ)
  invηΓ = CellField(inv(η) ./ get_array(∫(1) * dΓ), Γ)
  return (; η, ηΓ, invηΓ)
end

"""
    assemble_mortar_mass_matrix(M, N, Γ, dΓ)

Assembles the multiplier-space mass matrix `∫(λ*μ)dΓ`.
This is the operator used to project interface gaps onto the multiplier space.
"""
function assemble_mortar_mass_matrix(M, N, Γ, dΓ)
  return assemble_matrix((λ, μ) -> ∫(λ * μ) * dΓ, M, N)
end

"""
    project_to_multiplier_space(f, M, N, Γ, dΓ)

Computes the `L2` projection of the scalar interface field `f` onto the
multiplier space defined by `(M, N)`.
"""
function project_to_multiplier_space(f, M, N, Γ, dΓ)
  mass = assemble_mortar_mass_matrix(M, N, Γ, dΓ)
  rhs = assemble_vector(μ -> ∫(f * μ) * dΓ, N)
  return mass \ rhs
end

"""
    evaluate_mortar_gap(uh, M, N, Γ, dΓ, g)

Projects the scalar gap field `uh - g` onto the multiplier space.
Returns the multiplier-space coefficient vector.
"""
function evaluate_mortar_gap(uh, M, N, Γ, dΓ, g)
  return project_to_multiplier_space(uh - g, M, N, Γ, dΓ)
end

"""
    evaluate_mortar_gap(uh1, uh2, M, N, Γ, dΓ, g)

Projects the two-body scalar jump/gap field `uh1 - uh2 - g` onto the
multiplier space. Returns the multiplier-space coefficient vector.
"""
function evaluate_mortar_gap(uh1, uh2, M, N, Γ, dΓ, g)
  return project_to_multiplier_space(uh1 - uh2 - g, M, N, Γ, dΓ)
end

"""
    evaluate_mortar_contact_gap(uh_slave, uh_master, M, N, Γ, dΓ; gap=0.0)

Projects the signed contact gap `uh_slave - uh_master - gap` onto the
multiplier space. Positive values indicate penetration for the current
sign convention.
"""
function evaluate_mortar_contact_gap(uh_slave, uh_master, M, N, Γ, dΓ; gap=0.0)
  return evaluate_mortar_gap(uh_slave, uh_master, M, N, Γ, dΓ, gap)
end

"""
    project_contact_multiplier(λ; lower=0.0)

Projects the multiplier coefficients to the admissible contact cone.
The default enforces nonnegative multipliers.
"""
function project_contact_multiplier(λ::AbstractVector; lower=0.0)
  return max.(λ, lower)
end

"""
    mortar_multiplier_space(Γ; order=0, conformity=:L2, T=Float64)

Builds a multiplier FE pair `(M, N)` on the interface triangulation `Γ`,
with `N` the test space and `M` the trial space. The default `order=0`
corresponds to a piecewise-constant (`P0`) multiplier space.
"""
function mortar_multiplier_space(Γ; order::Integer=0, conformity=:L2, T::Type=Float64)
  reffe_λ = ReferenceFE(lagrangian, T, order)
  N = TestFESpace(Γ, reffe_λ, conformity=conformity)
  M = TrialFESpace(N)
  return (; M, N, reffe_λ)
end

"""
    mortar_multiplier_boundary(model; tags=nothing, degree, order=0, conformity=:L2, T=Float64)

Builds a boundary triangulation and the corresponding multiplier FE pair
for mortar methods. Returns `(Γ, dΓ, nΓ, M, N, reffe_λ)`.
"""
function mortar_multiplier_boundary(model; tags=nothing, degree::Integer, order::Integer=0, conformity=:L2, T::Type=Float64)
  bdry = contact_boundary(model; tags=tags, degree=degree)
  spaces = mortar_multiplier_space(bdry.Γ; order=order, conformity=conformity, T=T)
  return merge(bdry, spaces)
end

"""
    mortar_multiplier_geometry(geo::MortarContactGeometry; order=0, conformity=:L2, T=Float64)

Builds multiplier spaces on the mortar integration side of an explicit
master/slave contact geometry.
"""
function mortar_multiplier_geometry(geo::MortarContactGeometry; order::Integer=0, conformity=:L2, T::Type=Float64)
  spaces = mortar_multiplier_space(geo.Γmortar; order=order, conformity=conformity, T=T)
  return merge((; Γ=geo.Γmortar, dΓ=geo.dΓmortar, nΓ=geo.nmortar), spaces)
end

"""
    mortar_multiplier_supermesh(super::MortarSupermesh; order=0, conformity=:L2, T=Float64)

Builds multiplier spaces on the supermesh integration side.
"""
function mortar_multiplier_supermesh(super::MortarSupermesh; order::Integer=0, conformity=:L2, T::Type=Float64)
  spaces = mortar_multiplier_space(super.Γsuper; order=order, conformity=conformity, T=T)
  return merge((; Γ=super.Γsuper, dΓ=super.dΓsuper, nΓ=super.nsuper), spaces)
end

"""
    mortar_multiplier_interface(Ω_plus, Ω_minus; degree, order=0, conformity=:L2, T=Float64)

Builds an interface triangulation and the corresponding multiplier FE pair
for mortar methods. Returns `(Γ, dΓ, nΓ, M, N, reffe_λ)`.
"""
function mortar_multiplier_interface(Ω_plus, Ω_minus; degree::Integer, order::Integer=0, conformity=:L2, T::Type=Float64)
  iface = contact_interface(Ω_plus, Ω_minus; degree=degree)
  spaces = mortar_multiplier_space(iface.Γ; order=order, conformity=conformity, T=T)
  return merge(iface, spaces)
end

"""
    mortar_contact_gap_geometry(uh_slave, uh_master, geo::MortarContactGeometry, M, N; gap=0.0)

Evaluates the projected contact gap on the mortar integration side of an
explicit master/slave geometry. This currently uses the mortar-side measure
stored in `geo` and is designed to be the extension point for nonmatching
projection logic.
"""
function mortar_contact_gap_geometry(uh_slave, uh_master, geo::MortarContactGeometry, M, N; gap=0.0)
  return evaluate_mortar_contact_gap(uh_slave, uh_master, M, N, geo.Γmortar, geo.dΓmortar; gap=gap)
end

function _pair_item(data, i)
  return data isa AbstractVector ? data[i] : data
end

function _default_supermesh_gap_projection(uh_slave, uh_master, super::MortarSupermesh, M, N; gap=0.0)
  return evaluate_mortar_contact_gap(uh_slave, uh_master, M, N, super.Γsuper, super.dΓsuper; gap=gap)
end

function default_intersection_overlap_evaluator(uh_slave, uh_master, super::MortarSupermesh, M, N; gap=0.0)
  overlap = isnothing(super.overlap) ? nothing : validate_overlap_data(super.overlap)
  if isnothing(overlap) || overlap.status == :placeholder
    return _default_supermesh_gap_projection(uh_slave, uh_master, super, M, N; gap=gap)
  end
  throw(ArgumentError(
    "default_intersection_overlap_evaluator does not yet evaluate prepared overlap quadrature; pass overlap_evaluator=... that consumes super.overlap.pairs."
  ))
end

function _evaluate_intersection_supermesh_gap(
  uh_slave,
  uh_master,
  super::MortarSupermesh,
  M,
  N;
  gap=0.0,
  overlap_evaluator=nothing,
)
  if isnothing(overlap_evaluator)
    return default_intersection_overlap_evaluator(uh_slave, uh_master, super, M, N; gap=gap)
  end
  return overlap_evaluator(uh_slave, uh_master, super, M, N; gap=gap)
end

"""
    mortar_contact_gap_geometry(uh_slave, uh_masters, geo::OneToManyMortarContactGeometry, Ms, Ns; gap=0.0)

Evaluates the projected contact gap for each master/slave pair in a
one-to-many geometry bundle. Returns one multiplier-space gap vector per pair.
"""
function mortar_contact_gap_geometry(
  uh_slave,
  uh_masters::AbstractVector,
  geo::OneToManyMortarContactGeometry,
  Ms::AbstractVector,
  Ns::AbstractVector;
  gap=0.0,
)
  npairs = length(geo.pairs)
  length(uh_masters) == npairs || throw(ArgumentError("uh_masters must match the number of geometry pairs."))
  length(Ms) == npairs || throw(ArgumentError("Ms must match the number of geometry pairs."))
  length(Ns) == npairs || throw(ArgumentError("Ns must match the number of geometry pairs."))
  return [
    mortar_contact_gap_geometry(uh_slave, uh_masters[i], geo.pairs[i], Ms[i], Ns[i]; gap=_pair_item(gap, i))
    for i in 1:npairs
  ]
end

"""
    mortar_contact_gap_supermesh(uh_slave, uh_master, super::MortarSupermesh, M, N; gap=0.0, overlap_evaluator=nothing)

Evaluates the projected contact gap on the supermesh integration side.
At the current scaffold level this reuses the supermesh measure stored in
`super`, which is slave-side backed in `:slave_fallback` mode. If the
supermesh carries `strategy=:intersection` overlap metadata, a custom
`overlap_evaluator` may be provided to perform overlap-backed evaluation.
"""
function mortar_contact_gap_supermesh(
  uh_slave,
  uh_master,
  super::MortarSupermesh,
  M,
  N;
  gap=0.0,
  overlap_evaluator=nothing,
)
  overlap = super.overlap
  if !isnothing(overlap) && overlap.strategy == :intersection
    return _evaluate_intersection_supermesh_gap(
      uh_slave,
      uh_master,
      super,
      M,
      N;
      gap=gap,
      overlap_evaluator=overlap_evaluator,
    )
  end
  return _default_supermesh_gap_projection(uh_slave, uh_master, super, M, N; gap=gap)
end

"""
    mortar_contact_gap_supermesh(uh_slave, uh_masters, super::OneToManyMortarSupermesh, Ms, Ns; gap=0.0, overlap_evaluator=nothing)

Evaluates the projected contact gap for each pair in a one-to-many
supermesh bundle. Returns one multiplier-space gap vector per pair.
"""
function mortar_contact_gap_supermesh(
  uh_slave,
  uh_masters::AbstractVector,
  super::OneToManyMortarSupermesh,
  Ms::AbstractVector,
  Ns::AbstractVector;
  gap=0.0,
  overlap_evaluator=nothing,
)
  npairs = length(super.pairs)
  length(uh_masters) == npairs || throw(ArgumentError("uh_masters must match the number of supermesh pairs."))
  length(Ms) == npairs || throw(ArgumentError("Ms must match the number of supermesh pairs."))
  length(Ns) == npairs || throw(ArgumentError("Ns must match the number of supermesh pairs."))
  return [
    mortar_contact_gap_supermesh(
      uh_slave,
      uh_masters[i],
      super.pairs[i],
      Ms[i],
      Ns[i];
      gap=_pair_item(gap, i),
      overlap_evaluator=overlap_evaluator,
    )
    for i in 1:npairs
  ]
end

"""
    assemble_mortar_blocks(a::MortarAssembler, U, V, M, N, Γ, dΓ)

Assembles a standard mixed mortar block system on interface `Γ`:

- `Kuu = ∫(η*u*v)dΓ`
- `Kuλ = ∫(λ*v)dΓ`
- `Kλu = ∫(μ*u)dΓ`
- `Kλλ = -∫((1/η)*λ*μ)dΓ`

where `η = penalty / h` and `h` is represented through `penalty` scaling.
"""
function assemble_mortar_blocks(a::MortarAssembler, U, V, M, N, Γ, dΓ)
  cf = _mortar_penalty_cf(a, Γ, dΓ)
  ηΓ = cf.ηΓ
  invηΓ = cf.invηΓ

  Kuu = assemble_matrix((u, v) -> ∫(ηΓ * u * v) * dΓ, U, V)
  Kuλ = assemble_matrix((λ, v) -> ∫(λ * v) * dΓ, M, V)
  Kλu = assemble_matrix((u, μ) -> ∫(μ * u) * dΓ, U, N)
  Kλλ = assemble_matrix((λ, μ) -> ∫(-(invηΓ) * λ * μ) * dΓ, M, N)

  return (; Kuu, Kuλ, Kλu, Kλλ)
end

"""
    assemble_contact_matrix(a::MortarAssembler, U, V, M, N, Γ, dΓ)

Assembles the full mixed mortar matrix on product spaces
`X=[U,M]` (trial) and `Y=[V,N]` (test).
"""
function assemble_contact_matrix(a::MortarAssembler, U, V, M, N, Γ, dΓ)
  cf = _mortar_penalty_cf(a, Γ, dΓ)
  ηΓ = cf.ηΓ
  invηΓ = cf.invηΓ

  X = MultiFieldFESpace([U, M])
  Y = MultiFieldFESpace([V, N])

  form((u, λ), (v, μ)) = ∫(ηΓ * u * v + λ * v + μ * u - invηΓ * λ * μ) * dΓ
  return assemble_matrix(form, X, Y)
end

"""
    assemble_augmented_mortar_blocks(a::MortarAssembler, U, V, M, N, Γ, dΓ)

Assembles the augmented Lagrangian tangent blocks for mortar coupling.
At the scaffold level this matches the standard mixed tangent with
penalty-stabilized `Kλλ`.
"""
function assemble_augmented_mortar_blocks(a::MortarAssembler, U, V, M, N, Γ, dΓ)
  return assemble_mortar_blocks(a, U, V, M, N, Γ, dΓ)
end

"""
    assemble_augmented_mortar_matrix(a::MortarAssembler, U, V, M, N, Γ, dΓ)

Assembles the full augmented Lagrangian mortar tangent matrix on
`X=[U,M]` and `Y=[V,N]`.
"""
function assemble_augmented_mortar_matrix(a::MortarAssembler, U, V, M, N, Γ, dΓ)
  return assemble_contact_matrix(a, U, V, M, N, Γ, dΓ)
end

"""
    assemble_augmented_mortar_residual(a::MortarAssembler, uh, λh, V, N, Γ, dΓ, g)

Assembles the augmented Lagrangian mortar residual for the mixed fields
`u` and `λ` with interface gap/value `g`.
"""
function assemble_augmented_mortar_residual(a::MortarAssembler, uh, λh, V, N, Γ, dΓ, g)
  cf = _mortar_penalty_cf(a, Γ, dΓ)
  ηΓ = cf.ηΓ
  invηΓ = cf.invηΓ

  Y = MultiFieldFESpace([V, N])
  form((v, μ)) = ∫((λh + ηΓ * (uh - g)) * v + (uh - g - invηΓ * λh) * μ) * dΓ
  return assemble_vector(form, Y)
end

"""
    assemble_augmented_mortar_residual_blocks(a::MortarAssembler, uh, λh, V, N, Γ, dΓ, g)

Assembles the augmented Lagrangian mortar residual and splits it into
`(ru, rλ)`.
"""
function assemble_augmented_mortar_residual_blocks(a::MortarAssembler, uh, λh, V, N, Γ, dΓ, g)
  r = assemble_augmented_mortar_residual(a, uh, λh, V, N, Γ, dΓ, g)
  nu = num_free_dofs(V)
  nλ = num_free_dofs(N)
  return (ru=r[1:nu], rλ=r[(nu + 1):(nu + nλ)])
end

"""
    update_mortar_multiplier(a::MortarAssembler, λ, gap; projector=max)

Returns the augmented Lagrangian multiplier update `λ + η * gap`.
For contact-style projections, pass a `projector` such as `x -> max.(x, 0)`.
"""
function update_mortar_multiplier(a::MortarAssembler, λ::AbstractVector, gap::AbstractVector; projector=identity)
  length(λ) == length(gap) || throw(ArgumentError("λ and gap must have the same length."))
  return projector.(λ .+ a.params.penalty .* gap)
end

"""
    update_mortar_multiplier(a::MortarAssembler, λ, uh, M, N, Γ, dΓ, g; projector=identity)

Projects the scalar gap field `uh - g` to the multiplier space and applies
the augmented Lagrangian update.
"""
function update_mortar_multiplier(a::MortarAssembler, λ::AbstractVector, uh, M, N, Γ, dΓ, g; projector=identity)
  gap = evaluate_mortar_gap(uh, M, N, Γ, dΓ, g)
  return update_mortar_multiplier(a, λ, gap; projector=projector)
end

"""
    update_mortar_multiplier(a::MortarAssembler, λ, uh1, uh2, M, N, Γ, dΓ, g; projector=identity)

Projects the two-body scalar gap field `uh1 - uh2 - g` to the multiplier
space and applies the augmented Lagrangian update.
"""
function update_mortar_multiplier(a::MortarAssembler, λ::AbstractVector, uh1, uh2, M, N, Γ, dΓ, g; projector=identity)
  gap = evaluate_mortar_gap(uh1, uh2, M, N, Γ, dΓ, g)
  return update_mortar_multiplier(a, λ, gap; projector=projector)
end

"""
    update_mortar_contact_multiplier(a::MortarAssembler, λ, gap; lower=0.0)

Applies an augmented Lagrangian multiplier update followed by projection
to the contact cone.
"""
function update_mortar_contact_multiplier(a::MortarAssembler, λ::AbstractVector, gap::AbstractVector; lower=0.0)
  return update_mortar_multiplier(a, λ, gap; projector=x -> max(x, lower))
end

"""
    update_mortar_contact_multiplier(a::MortarAssembler, λ, uh_slave, uh_master, M, N, Γ, dΓ;
                                     gap=0.0, lower=0.0)

Projects the slave-master contact gap to the multiplier space, then
updates and projects the multiplier coefficients.
"""
function update_mortar_contact_multiplier(
  a::MortarAssembler,
  λ::AbstractVector,
  uh_slave,
  uh_master,
  M,
  N,
  Γ,
  dΓ;
  gap=0.0,
  lower=0.0,
)
  gap_vec = evaluate_mortar_contact_gap(uh_slave, uh_master, M, N, Γ, dΓ; gap=gap)
  return update_mortar_contact_multiplier(a, λ, gap_vec; lower=lower)
end

"""
    mortar_contact_active_set(λ, gap; tol=0.0)

Returns a boolean active-set indicator for the projected multiplier update
criterion `λ + gap > tol`.
"""
function mortar_contact_active_set(λ::AbstractVector, gap::AbstractVector; tol=0.0)
  length(λ) == length(gap) || throw(ArgumentError("λ and gap must have the same length."))
  return (λ .+ gap) .> tol
end

"""
    mortar_contact_active_set(a::MortarAssembler, λ, uh_slave, uh_master, M, N, Γ, dΓ;
                              gap=0.0, tol=0.0)

Evaluates the projected slave-master contact gap on the multiplier space
and returns the corresponding active-set indicator.
"""
function mortar_contact_active_set(
  a::MortarAssembler,
  λ::AbstractVector,
  uh_slave,
  uh_master,
  M,
  N,
  Γ,
  dΓ;
  gap=0.0,
  tol=0.0,
)
  gap_vec = evaluate_mortar_contact_gap(uh_slave, uh_master, M, N, Γ, dΓ; gap=gap)
  return mortar_contact_active_set(λ, a.params.penalty .* gap_vec; tol=tol)
end

"""
    mortar_al_state(λ, gap, active)

Small named-tuple constructor for augmented Lagrangian mortar state.
"""
mortar_al_state(λ::AbstractVector, gap::AbstractVector, active) = (; λ, gap, active)

function _validate_one_to_many_states(states::AbstractVector)
  isempty(states) && throw(ArgumentError("states must not be empty."))
  ndofs = length(states[1].gap)
  for (i, state) in pairs(states)
    length(state.λ) == ndofs || throw(ArgumentError("state $i has inconsistent λ length."))
    length(state.gap) == ndofs || throw(ArgumentError("state $i has inconsistent gap length."))
    length(state.active) == ndofs || throw(ArgumentError("state $i has inconsistent active length."))
  end
  return ndofs
end

function _one_to_many_score(state, strategy::Symbol)
  if strategy == :max_gap
    return state.gap
  elseif strategy == :max_lambda
    return state.λ
  elseif strategy == :max_augmented
    return state.λ .+ state.gap
  else
    throw(ArgumentError("unsupported one-to-many resolution strategy $strategy"))
  end
end

"""
    resolve_one_to_many_contact(states; strategy=:max_gap, tol=0.0)

Resolves one-to-many contact competition between multiple pair states by
selecting a single winning master for each multiplier dof. Returns the
winner index per dof and masked pair states with only the winning dofs active.
"""
function resolve_one_to_many_contact(states::AbstractVector; strategy::Symbol=:max_gap, tol=0.0)
  ndofs = _validate_one_to_many_states(states)
  npairs = length(states)
  winners = zeros(Int, ndofs)
  scores = fill(-Inf, npairs, ndofs)

  for i in 1:npairs
    pair_score = _one_to_many_score(states[i], strategy)
    @inbounds for j in 1:ndofs
      if states[i].active[j] && pair_score[j] > tol
        scores[i, j] = pair_score[j]
      end
    end
  end

  @inbounds for j in 1:ndofs
    best = findmax(view(scores, :, j))
    winners[j] = isfinite(best[1]) ? best[2] : 0
  end

  resolved = [
    mortar_al_state(
      states[i].λ .* (winners .== i),
      states[i].gap .* (winners .== i),
      winners .== i,
    )
    for i in 1:npairs
  ]
  return (; winners, states=resolved, strategy)
end

"""
    update_mortar_al_state(a::MortarAssembler, λ, uh_slave, uh_master, M, N, Γ, dΓ;
                           gap=0.0, lower=0.0, tol=0.0)

Evaluates the multiplier-space gap, updates the contact multiplier, and
computes the active set. Returns `(λ, gap, active)`.
"""
function update_mortar_al_state(
  a::MortarAssembler,
  λ::AbstractVector,
  uh_slave,
  uh_master,
  M,
  N,
  Γ,
  dΓ;
  gap=0.0,
  lower=0.0,
  tol=0.0,
)
  gap_vec = evaluate_mortar_contact_gap(uh_slave, uh_master, M, N, Γ, dΓ; gap=gap)
  λnew = update_mortar_contact_multiplier(a, λ, gap_vec; lower=lower)
  active = mortar_contact_active_set(λnew, a.params.penalty .* gap_vec; tol=tol)
  return mortar_al_state(λnew, gap_vec, active)
end

"""
    update_mortar_al_state(a::MortarAssembler, λs, uh_slave, uh_masters, geo::OneToManyMortarContactGeometry, Ms, Ns;
                           gap=0.0, lower=0.0, tol=0.0)

Updates the augmented Lagrangian contact state for each master/slave pair in
a one-to-many geometry bundle. Returns one `(λ, gap, active)` state per pair.
"""
function update_mortar_al_state(
  a::MortarAssembler,
  λs::AbstractVector,
  uh_slave,
  uh_masters::AbstractVector,
  geo::OneToManyMortarContactGeometry,
  Ms::AbstractVector,
  Ns::AbstractVector;
  gap=0.0,
  lower=0.0,
  tol=0.0,
)
  npairs = length(geo.pairs)
  length(λs) == npairs || throw(ArgumentError("λs must match the number of geometry pairs."))
  length(uh_masters) == npairs || throw(ArgumentError("uh_masters must match the number of geometry pairs."))
  length(Ms) == npairs || throw(ArgumentError("Ms must match the number of geometry pairs."))
  length(Ns) == npairs || throw(ArgumentError("Ns must match the number of geometry pairs."))
  return [
    update_mortar_al_state(
      a,
      λs[i],
      uh_slave,
      uh_masters[i],
      Ms[i],
      Ns[i],
      geo.pairs[i].Γmortar,
      geo.pairs[i].dΓmortar;
      gap=_pair_item(gap, i),
      lower=_pair_item(lower, i),
      tol=_pair_item(tol, i),
    )
    for i in 1:npairs
  ]
end

"""
    search_one_to_many_mortar_contact(a::MortarAssembler, λs, uh_slave, uh_masters,
                                      geo::OneToManyMortarContactGeometry, Ms, Ns;
                                      gap=0.0, lower=0.0, tol=0.0, strategy=:max_gap)

Computes one augmented-Lagrangian state per pair and resolves one-to-many
competition by selecting a single winning master for each multiplier dof.
"""
function search_one_to_many_mortar_contact(
  a::MortarAssembler,
  λs::AbstractVector,
  uh_slave,
  uh_masters::AbstractVector,
  geo::OneToManyMortarContactGeometry,
  Ms::AbstractVector,
  Ns::AbstractVector;
  gap=0.0,
  lower=0.0,
  tol=0.0,
  strategy::Symbol=:max_gap,
)
  states = update_mortar_al_state(a, λs, uh_slave, uh_masters, geo, Ms, Ns; gap=gap, lower=lower, tol=tol)
  return resolve_one_to_many_contact(states; strategy=strategy, tol=tol)
end

"""
    update_mortar_al_state(a::MortarAssembler, λs, uh_slave, uh_masters, super::OneToManyMortarSupermesh, Ms, Ns;
                           gap=0.0, lower=0.0, tol=0.0)

Updates the augmented Lagrangian contact state for each pair in a
one-to-many supermesh bundle.
"""
function update_mortar_al_state(
  a::MortarAssembler,
  λs::AbstractVector,
  uh_slave,
  uh_masters::AbstractVector,
  super::OneToManyMortarSupermesh,
  Ms::AbstractVector,
  Ns::AbstractVector;
  gap=0.0,
  lower=0.0,
  tol=0.0,
)
  npairs = length(super.pairs)
  length(λs) == npairs || throw(ArgumentError("λs must match the number of supermesh pairs."))
  length(uh_masters) == npairs || throw(ArgumentError("uh_masters must match the number of supermesh pairs."))
  length(Ms) == npairs || throw(ArgumentError("Ms must match the number of supermesh pairs."))
  length(Ns) == npairs || throw(ArgumentError("Ns must match the number of supermesh pairs."))
  return [
    update_mortar_al_state(
      a,
      λs[i],
      uh_slave,
      uh_masters[i],
      Ms[i],
      Ns[i],
      super.pairs[i].Γsuper,
      super.pairs[i].dΓsuper;
      gap=_pair_item(gap, i),
      lower=_pair_item(lower, i),
      tol=_pair_item(tol, i),
    )
    for i in 1:npairs
  ]
end

"""
    search_one_to_many_mortar_contact(a::MortarAssembler, λs, uh_slave, uh_masters,
                                      super::OneToManyMortarSupermesh, Ms, Ns;
                                      gap=0.0, lower=0.0, tol=0.0, strategy=:max_gap)

Computes one augmented-Lagrangian state per pair on the one-to-many
supermesh bundle and resolves master competition per multiplier dof.
"""
function search_one_to_many_mortar_contact(
  a::MortarAssembler,
  λs::AbstractVector,
  uh_slave,
  uh_masters::AbstractVector,
  super::OneToManyMortarSupermesh,
  Ms::AbstractVector,
  Ns::AbstractVector;
  gap=0.0,
  lower=0.0,
  tol=0.0,
  strategy::Symbol=:max_gap,
)
  states = update_mortar_al_state(a, λs, uh_slave, uh_masters, super, Ms, Ns; gap=gap, lower=lower, tol=tol)
  return resolve_one_to_many_contact(states; strategy=strategy, tol=tol)
end
