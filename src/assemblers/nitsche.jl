Base.@kwdef struct NitscheParams{T}
  gamma::T
  theta::T = one(T)
  h::T = one(T)
end

struct NitscheAssembler{T} <: AbstractContactAssembler
  params::NitscheParams{T}
end

function NitscheAssembler(; gamma::Real, theta::Real=1.0, h::Real=1.0)
  T = promote_type(typeof(gamma), typeof(theta), typeof(h))
  return NitscheAssembler(NitscheParams{T}(gamma=T(gamma), theta=T(theta), h=T(h)))
end

"""
    assemble_contact_matrix(a::NitscheAssembler, A_bulk; symmetric=true)

Returns a prototype matrix assembled from an existing bulk matrix `A_bulk`
plus a scalar Nitsche penalty coefficient on its diagonal.

This is a development scaffold: replace this with facet/coupling terms
built from Gridap measures and trial/test spaces.
"""
function assemble_contact_matrix(a::NitscheAssembler, A_bulk::AbstractMatrix; symmetric::Bool=true)
  n, m = size(A_bulk)
  n == m || throw(ArgumentError("A_bulk must be square, got size $(size(A_bulk))."))
  penalty = a.params.gamma / a.params.h
  A = copy(A_bulk)
  @inbounds for i in 1:n
    A[i, i] += penalty
  end
  if symmetric
    return 0.5 * (A + transpose(A))
  end
  return A
end

"""
    assemble_contact_matrix(form, U, V, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))

Assembles `∫(form(u,v,nΓ,params))*dΓ` with Gridap weak-form syntax.
`form` must return an integrand expression.
"""
function assemble_contact_matrix(form::Function, U, V, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))
  return assemble_matrix((u, v) -> ∫(form(u, v, nΓ, params)) * dΓ, U, V)
end

"""
    assemble_contact_vector(form, V, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))

Assembles `∫(form(v,nΓ,params))*dΓ` with Gridap weak-form syntax.
"""
function assemble_contact_vector(form::Function, V, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))
  return assemble_vector(v -> ∫(form(v, nΓ, params)) * dΓ, V)
end

function _nitsche_penalty_cf(params::NitscheParams, Γ, dΓ)
  β = params.gamma / params.h
  return CellField(β ./ get_array(∫(1) * dΓ), Γ)
end

function _default_nitsche_bilinear(u, v, nΓ, params::NitscheParams, βΓ)
  return βΓ * u * v - (∇(u) ⋅ nΓ) * v - params.theta * (∇(v) ⋅ nΓ) * u
end

function _default_nitsche_linear(v, nΓ, params::NitscheParams, βΓ, g)
  return βΓ * g * v - params.theta * (∇(v) ⋅ nΓ) * g
end

function _default_two_body_nitsche_bilinear(u1, u2, v1, v2, nΓ, params::NitscheParams, βΓ)
  jump_u = u1 - u2
  jump_v = v1 - v2
  return βΓ * jump_u * jump_v - (∇(jump_u) ⋅ nΓ) * jump_v - params.theta * (∇(jump_v) ⋅ nΓ) * jump_u
end

function _default_two_body_nitsche_linear(v1, v2, nΓ, params::NitscheParams, βΓ, g)
  jump_v = v1 - v2
  return βΓ * g * jump_v - params.theta * (∇(jump_v) ⋅ nΓ) * g
end

function _default_two_body_nitsche_residual(uh1, uh2, v1, v2, nΓ, params::NitscheParams, βΓ, activeΓ, g)
  jump_u = uh1 - uh2 - g
  jump_v = v1 - v2
  return activeΓ * (βΓ * jump_u * jump_v - (∇(jump_u) ⋅ nΓ) * jump_v - params.theta * (∇(jump_v) ⋅ nΓ) * jump_u)
end

function _default_two_body_nitsche_tangent(u1, u2, v1, v2, nΓ, params::NitscheParams, βΓ, activeΓ)
  jump_u = u1 - u2
  jump_v = v1 - v2
  return activeΓ * (βΓ * jump_u * jump_v - (∇(jump_u) ⋅ nΓ) * jump_v - params.theta * (∇(jump_v) ⋅ nΓ) * jump_u)
end

function _split_2x2_blocks(A, row_sizes::NTuple{2,Int}, col_sizes::NTuple{2,Int})
  i1 = 1:row_sizes[1]
  i2 = (row_sizes[1] + 1):(row_sizes[1] + row_sizes[2])
  j1 = 1:col_sizes[1]
  j2 = (col_sizes[1] + 1):(col_sizes[1] + col_sizes[2])
  return (
    K11=sparse(A[i1, j1]),
    K12=sparse(A[i1, j2]),
    K21=sparse(A[i2, j1]),
    K22=sparse(A[i2, j2]),
  )
end

function _split_2_blocks(b, sizes::NTuple{2,Int})
  i1 = 1:sizes[1]
  i2 = (sizes[1] + 1):(sizes[1] + sizes[2])
  return (b1=b[i1], b2=b[i2])
end

function _contact_field_sizes(X, Y)
  length(X) == 2 || throw(ArgumentError("contact block assembly currently expects exactly 2 trial fields, got $(length(X))"))
  length(Y) == 2 || throw(ArgumentError("contact block assembly currently expects exactly 2 test fields, got $(length(Y))"))
  row_sizes = (num_free_dofs(Y[1]), num_free_dofs(Y[2]))
  col_sizes = (num_free_dofs(X[1]), num_free_dofs(X[2]))
  return (; row_sizes, col_sizes)
end

function _contact_vector_sizes(Y)
  length(Y) == 2 || throw(ArgumentError("contact block vector assembly currently expects exactly 2 test fields, got $(length(Y))"))
  return (num_free_dofs(Y[1]), num_free_dofs(Y[2]))
end

function _contact_weight_cf(weight, Γ, dΓ)
  weight isa Number && return weight
  return weight
end

"""
    assemble_contact_matrix(a::NitscheAssembler, U, V, Γ, dΓ; form=_default_nitsche_bilinear)

Assembles the Nitsche boundary bilinear form for scalar H1 spaces:

`∫(β*u*v - (∇u⋅n)*v - θ*(∇v⋅n)*u)dΓ`, with `β = gamma / h`.

You can override `form(u,v,nΓ,params,βΓ)` to inject a custom weak form.
"""
function assemble_contact_matrix(
  a::NitscheAssembler,
  U,
  V,
  Γ,
  dΓ;
  form::Function=_default_nitsche_bilinear,
)
  nΓ = get_normal_vector(Γ)
  βΓ = _nitsche_penalty_cf(a.params, Γ, dΓ)
  wrapped_form(u, v, n, params) = form(u, v, n, params, βΓ)
  return assemble_contact_matrix(wrapped_form, U, V, Γ, dΓ; params=a.params, nΓ=nΓ)
end

"""
    assemble_contact_vector(a::NitscheAssembler, V, Γ, dΓ, g; form=_default_nitsche_linear)

Assembles the Nitsche boundary linear form for prescribed boundary value `g`:

`∫(β*g*v - θ*(∇v⋅n)*g)dΓ`, with `β = gamma / h`.

You can override `form(v,nΓ,params,βΓ,g)` to inject a custom weak form.
"""
function assemble_contact_vector(
  a::NitscheAssembler,
  V,
  Γ,
  dΓ,
  g;
  form::Function=_default_nitsche_linear,
)
  nΓ = get_normal_vector(Γ)
  βΓ = _nitsche_penalty_cf(a.params, Γ, dΓ)
  wrapped_form(v, n, params) = form(v, n, params, βΓ, g)
  return assemble_contact_vector(wrapped_form, V, Γ, dΓ; params=a.params, nΓ=nΓ)
end

"""
    assemble_contact_blocks(form, U1, V1, U2, V2, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))

Assembles a two-body contact bilinear form on the product spaces
`X = [U1,U2]` and `Y = [V1,V2]`, then splits the result into
`(K11, K12, K21, K22)`.
"""
function assemble_contact_blocks(form::Function, U1, V1, U2, V2, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))
  X = MultiFieldFESpace([U1, U2])
  Y = MultiFieldFESpace([V1, V2])
  coupled_form((u1, u2), (v1, v2)) = ∫(form(u1, u2, v1, v2, nΓ, params)) * dΓ
  return assemble_contact_blocks(coupled_form, X, Y)
end

"""
    assemble_contact_blocks(form, X, Y)

Assembles a Gridap-style two-field bilinear form `form((u1,u2),(v1,v2))` on
`X` and `Y`, then splits the result into `(K11, K12, K21, K22)`.
"""
function assemble_contact_blocks(form::Function, X::MultiFieldFESpace, Y::MultiFieldFESpace)
  K = assemble_contact_matrix(form, X, Y)
  sizes = _contact_field_sizes(X, Y)
  return _split_2x2_blocks(K, sizes.row_sizes, sizes.col_sizes)
end

"""
    assemble_contact_matrix(form, U1, V1, U2, V2, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))

Assembles a two-body contact bilinear form on `[U1,U2] x [V1,V2]` and returns
its full coupled matrix.
"""
function assemble_contact_matrix(form::Function, U1, V1, U2, V2, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))
  X = MultiFieldFESpace([U1, U2])
  Y = MultiFieldFESpace([V1, V2])
  coupled_form((u1, u2), (v1, v2)) = ∫(form(u1, u2, v1, v2, nΓ, params)) * dΓ
  return assemble_contact_matrix(coupled_form, X, Y)
end

"""
    assemble_contact_matrix(form, X, Y)

Assembles a Gridap-style two-field bilinear form `form((u1,u2),(v1,v2))` on
`X` and `Y` and returns the full coupled matrix.
"""
function assemble_contact_matrix(form::Function, X::MultiFieldFESpace, Y::MultiFieldFESpace)
  try
    return assemble_matrix(form, X, Y)
  catch err
    if err isa AssertionError && occursin("same background discrete model", sprint(showerror, err))
      throw(ArgumentError(
        "current Nitsche contact assembly requires all fields to share the same background discrete model; nonmatching or separate-model Nitsche contact assembly is not implemented yet"
      ))
    end
    rethrow(err)
  end
end

"""
    assemble_contact_blocks(a::NitscheAssembler, U1, V1, U2, V2, Γ, dΓ;
                            form=_default_two_body_nitsche_bilinear)

Assembles the default two-body Nitsche jump form and returns
the split block matrices `(K11, K12, K21, K22)`.
"""
function assemble_contact_blocks(
  a::NitscheAssembler,
  U1,
  V1,
  U2,
  V2,
  Γ,
  dΓ;
  form::Function=_default_two_body_nitsche_bilinear,
)
  nΓ = get_normal_vector(Γ)
  βΓ = _nitsche_penalty_cf(a.params, Γ, dΓ)
  wrapped_form(u1, u2, v1, v2, n, params) = form(u1, u2, v1, v2, n, params, βΓ)
  return assemble_contact_blocks(wrapped_form, U1, V1, U2, V2, Γ, dΓ; params=a.params, nΓ=nΓ)
end

"""
    assemble_contact_matrix(a::NitscheAssembler, U1, V1, U2, V2, Γ, dΓ;
                            form=_default_two_body_nitsche_bilinear)

Assembles the default two-body Nitsche jump form and returns the full
coupled matrix on `[U1,U2] x [V1,V2]`.
"""
function assemble_contact_matrix(
  a::NitscheAssembler,
  U1,
  V1,
  U2,
  V2,
  Γ,
  dΓ;
  form::Function=_default_two_body_nitsche_bilinear,
)
  blocks = assemble_contact_blocks(a, U1, V1, U2, V2, Γ, dΓ; form=form)
  return assemble_blocks(block_matrix((blocks.K11, blocks.K12), (blocks.K21, blocks.K22)))
end

"""
    assemble_contact_vector(form, V1, V2, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))

Assembles a two-body contact linear form on `[V1,V2]` and returns the
full coupled right-hand side vector.
"""
function assemble_contact_vector(form::Function, V1, V2, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))
  Y = MultiFieldFESpace([V1, V2])
  coupled_form((v1, v2)) = ∫(form(v1, v2, nΓ, params)) * dΓ
  return assemble_contact_vector(coupled_form, Y)
end

"""
    assemble_contact_vector(form, Y)

Assembles a Gridap-style two-field linear form `form((v1,v2))` on `Y` and
returns the full coupled vector.
"""
function assemble_contact_vector(form::Function, Y::MultiFieldFESpace)
  return assemble_vector(form, Y)
end

"""
    assemble_contact_block_vector(form, Y)

Assembles a Gridap-style two-field linear form `form((v1,v2))` on `Y` and
returns the split block vectors `(b1, b2)`.
"""
function assemble_contact_block_vector(form::Function, Y::MultiFieldFESpace)
  b = assemble_contact_vector(form, Y)
  return _split_2_blocks(b, _contact_vector_sizes(Y))
end

"""
    assemble_contact_vector(a::NitscheAssembler, V1, V2, Γ, dΓ, g;
                            form=_default_two_body_nitsche_linear)

Assembles the default two-body Nitsche linear form associated with a
prescribed interface gap/value `g` and returns the full coupled vector.
"""
function assemble_contact_vector(
  a::NitscheAssembler,
  V1,
  V2,
  Γ,
  dΓ,
  g;
  form::Function=_default_two_body_nitsche_linear,
)
  nΓ = get_normal_vector(Γ)
  βΓ = _nitsche_penalty_cf(a.params, Γ, dΓ)
  wrapped_form(v1, v2, n, params) = form(v1, v2, n, params, βΓ, g)
  return assemble_contact_vector(wrapped_form, V1, V2, Γ, dΓ; params=a.params, nΓ=nΓ)
end

"""
    assemble_contact_block_vector(a::NitscheAssembler, V1, V2, Γ, dΓ, g;
                                  form=_default_two_body_nitsche_linear)

Assembles the default two-body Nitsche linear form and returns the split
block vectors `(b1, b2)`.
"""
function assemble_contact_block_vector(
  a::NitscheAssembler,
  V1,
  V2,
  Γ,
  dΓ,
  g;
  form::Function=_default_two_body_nitsche_linear,
)
  b = assemble_contact_vector(a, V1, V2, Γ, dΓ, g; form=form)
  return _split_2_blocks(b, (num_free_dofs(V1), num_free_dofs(V2)))
end

"""
    assemble_contact_tangent(a::NitscheAssembler, U1, V1, U2, V2, Γ, dΓ;
                             active=1.0, form=_default_two_body_nitsche_tangent)

Assembles the tangent matrix for a two-body Nitsche contact iteration
with a frozen active set `active`.
"""
function assemble_contact_tangent(
  a::NitscheAssembler,
  U1,
  V1,
  U2,
  V2,
  Γ,
  dΓ;
  active=1.0,
  form::Function=_default_two_body_nitsche_tangent,
)
  blocks = assemble_contact_tangent_blocks(a, U1, V1, U2, V2, Γ, dΓ; active=active, form=form)
  return assemble_blocks(block_matrix((blocks.K11, blocks.K12), (blocks.K21, blocks.K22)))
end

"""
    assemble_contact_tangent_blocks(a::NitscheAssembler, U1, V1, U2, V2, Γ, dΓ;
                                    active=1.0, form=_default_two_body_nitsche_tangent)

Assembles the tangent matrix for a two-body Nitsche contact iteration
and returns the split block matrices `(K11, K12, K21, K22)`.
"""
function assemble_contact_tangent_blocks(
  a::NitscheAssembler,
  U1,
  V1,
  U2,
  V2,
  Γ,
  dΓ;
  active=1.0,
  form::Function=_default_two_body_nitsche_tangent,
)
  nΓ = get_normal_vector(Γ)
  βΓ = _nitsche_penalty_cf(a.params, Γ, dΓ)
  activeΓ = _contact_weight_cf(active, Γ, dΓ)
  wrapped_form(u1, u2, v1, v2, n, params) = form(u1, u2, v1, v2, n, params, βΓ, activeΓ)
  return assemble_contact_blocks(wrapped_form, U1, V1, U2, V2, Γ, dΓ; params=a.params, nΓ=nΓ)
end

"""
    assemble_contact_residual(form, uh1, uh2, V1, V2, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))

Assembles a two-body contact residual vector on `[V1,V2]`.
"""
function assemble_contact_residual(form::Function, uh1, uh2, V1, V2, Γ, dΓ; params=nothing, nΓ=get_normal_vector(Γ))
  Y = MultiFieldFESpace([V1, V2])
  coupled_form((v1, v2)) = ∫(form(uh1, uh2, v1, v2, nΓ, params)) * dΓ
  return assemble_vector(coupled_form, Y)
end

"""
    assemble_contact_residual(a::NitscheAssembler, uh1, uh2, V1, V2, Γ, dΓ, g;
                              active=1.0, form=_default_two_body_nitsche_residual)

Assembles the residual vector for a two-body Nitsche contact iteration
with current iterates `uh1`, `uh2`, frozen active set `active`, and
prescribed gap/value `g`.
"""
function assemble_contact_residual(
  a::NitscheAssembler,
  uh1,
  uh2,
  V1,
  V2,
  Γ,
  dΓ,
  g;
  active=1.0,
  form::Function=_default_two_body_nitsche_residual,
)
  nΓ = get_normal_vector(Γ)
  βΓ = _nitsche_penalty_cf(a.params, Γ, dΓ)
  activeΓ = _contact_weight_cf(active, Γ, dΓ)
  wrapped_form(uhp1, uhp2, v1, v2, n, params) = form(uhp1, uhp2, v1, v2, n, params, βΓ, activeΓ, g)
  return assemble_contact_residual(wrapped_form, uh1, uh2, V1, V2, Γ, dΓ; params=a.params, nΓ=nΓ)
end

"""
    assemble_contact_residual_blocks(a::NitscheAssembler, uh1, uh2, V1, V2, Γ, dΓ, g;
                                     active=1.0, form=_default_two_body_nitsche_residual)

Assembles the residual vector for a two-body Nitsche contact iteration
and returns the split block vectors `(b1, b2)`.
"""
function assemble_contact_residual_blocks(
  a::NitscheAssembler,
  uh1,
  uh2,
  V1,
  V2,
  Γ,
  dΓ,
  g;
  active=1.0,
  form::Function=_default_two_body_nitsche_residual,
)
  b = assemble_contact_residual(a, uh1, uh2, V1, V2, Γ, dΓ, g; active=active, form=form)
  return _split_2_blocks(b, (num_free_dofs(V1), num_free_dofs(V2)))
end
