# GridapContact.jl

`GridapContact` is a Gridap-compatible Julia package scaffold for contact methods (Mortar / Nitsche).

## Environment

This repository uses a local Julia project and local depots:

- `Project.toml`
- `Manifest.toml`
- `.julia_depot/`
- `.juliaup/`

Use the wrapper so the correct environment is always selected:

```bash
./run_julia.sh
```

## Quick start: how to write contact

There are two layers in this package:

1. low-level: write the bulk weak forms and the contact weak form yourself
2. high-level: use `contact_pair(...)`, `contact_group(...)`, and `assemble_contact(...)`

If you want to understand how the global matrix is built, start from the
low-level path.

### Low-level: bulk forms + contact form

For a two-body problem, the assembly logic is:

1. assemble the bulk operator of body 1
2. assemble the bulk operator of body 2
3. assemble the contact coupling blocks on the contact face
4. add them into one block system

For the current scalar two-body Nitsche scaffold, the contact term is written
with the jump
`[[u]] = u_master - u_slave`, `[[v]] = v_master - v_slave`
on the chosen contact integration side `Γ`:

```math
a_\Gamma(u,v) = \int_\Gamma \left( \beta\,[\![u]\!][\![v]\!] - (\nabla [\![u]\!] \cdot n)[\![v]\!] - \theta(\nabla [\![v]\!] \cdot n)[\![u]\!] \right)\, d\Gamma,
\quad \beta = \gamma / h.
```

With a gap `g`, the right-hand side uses the same contact face:

```math
\ell_\Gamma(v) = \int_\Gamma \left( \beta\,g\,[\![v]\!] - \theta (\nabla [\![v]\!] \cdot n) g \right) d\Gamma.
```

A minimal low-level workflow looks like this.

#### 1. Prepare two bodies and pick the contact face

```julia
using Gridap
using GridapContact

master_model = CartesianDiscreteModel((0.0, 1.0, 0.0, 1.0), (4, 4))
slave_model  = CartesianDiscreteModel((1.05, 2.05, 0.0, 1.0), (4, 4))
reffe = ReferenceFE(lagrangian, Float64, 1)

Vmaster = TestFESpace(master_model, reffe)
Umaster = TrialFESpace(Vmaster)
Vslave = TestFESpace(slave_model, reffe)
Uslave = TrialFESpace(Vslave)

Ωmaster = Triangulation(master_model)
Ωslave = Triangulation(slave_model)
dΩmaster = Measure(Ωmaster, 2)
dΩslave = Measure(Ωslave, 2)

# Replace these with the actual labels of the facing boundaries.
# At the low level, Γ is the integration side used for the contact form.
master_bdry = contact_boundary(master_model; tags="right", degree=2)
Γ, dΓ, nΓ = master_bdry.Γ, master_bdry.dΓ, master_bdry.nΓ
```

Here the two rectangles are separated by `0.05`, so the initial gap is visible
in the geometry.

#### 2. Assemble the bulk matrices with standard Gridap forms

```julia
am(u, v) = ∫(∇(u) ⋅ ∇(v)) * dΩmaster
as(u, v) = ∫(∇(u) ⋅ ∇(v)) * dΩslave
lm(v) = ∫(0.0 * v) * dΩmaster
ls(v) = ∫(0.0 * v) * dΩslave

Kmaster = assemble_matrix(am, Umaster, Vmaster)
Kslave  = assemble_matrix(as, Uslave, Vslave)
fmaster = assemble_vector(lm, Vmaster)
fslave  = assemble_vector(ls, Vslave)
```

This part is just Gridap. `GridapContact` does not replace the bulk weak form.

At this stage, the uncoupled system is

```math
K_{bulk} = \begin{bmatrix} K_{master} & 0 \\ 0 & K_{slave} \end{bmatrix}.
```

#### 3. Assemble the contact blocks from the weak form

Write the contact integrands in the same style as a Gridap weak form: first
name the jump terms, then define the bilinear and linear integrands that will
be integrated on `Γ`.

```julia
asm = NitscheAssembler(gamma=10.0, theta=1.0, h=0.25)
βΓ = CellField((asm.params.gamma / asm.params.h) ./ get_array(∫(1) * dΓ), Γ)
g = 0.05

X = MultiFieldFESpace([Umaster, Uslave])
Y = MultiFieldFESpace([Vmaster, Vslave])

jump_u(u1, u2) = u1 - u2
jump_v(v1, v2) = v1 - v2

aΓ((u1, u2), (v1, v2)) = ∫(
  βΓ * jump_u(u1, u2) * jump_v(v1, v2) -
  (∇(jump_u(u1, u2)) ⋅ nΓ) * jump_v(v1, v2) -
  asm.params.theta * (∇(jump_v(v1, v2)) ⋅ nΓ) * jump_u(u1, u2)
) * dΓ

lΓ((v1, v2)) = ∫(
  βΓ * g * jump_v(v1, v2) -
  asm.params.theta * (∇(jump_v(v1, v2)) ⋅ nΓ) * g
) * dΓ

KΓ = assemble_contact_blocks(aΓ, X, Y)
rΓ = assemble_contact_block_vector(lΓ, Y)
```

This is now aligned with the usual Gridap style: define the weak form first,
then assemble it on the chosen trial and test spaces. `assemble_contact_blocks`
is the package helper that assembles the coupled form on `X` and `Y` and splits
it into `K11`, `K12`, `K21`, `K22`.

Now the contact weak form appears explicitly. The result is a `2 x 2` block
coupling:

```math
K_{contact} = \begin{bmatrix}
K_{mm}^{\Gamma} & K_{ms}^{\Gamma} \\
K_{sm}^{\Gamma} & K_{ss}^{\Gamma}
\end{bmatrix},
\quad
r_{contact} = \begin{bmatrix} r_m^{\Gamma} \\ r_s^{\Gamma} \end{bmatrix}.
```

#### 4. Merge bulk and contact into one global system

```julia
builder = CoupledSystemBuilder()
register_block!(builder, :master, num_free_dofs(Vmaster))
register_block!(builder, :slave, num_free_dofs(Vslave))

add_structural_block!(builder, :master, :master, Kmaster)
add_structural_block!(builder, :slave, :slave, Kslave)
add_structural_rhs!(builder, :master, fmaster)
add_structural_rhs!(builder, :slave, fslave)

ops = penalty_contact_operators(
  KΓ.K11, KΓ.K12, KΓ.K21, KΓ.K22;
  rm=rΓ.b1,
  rs=rΓ.b2,
)
add_contact!(builder, ops; master=:master, slave=:slave)

system = build_system(builder)
```

So the final matrix is

```math
K = K_{bulk} + K_{contact}
= \begin{bmatrix}
K_{master} + K_{mm}^{\Gamma} & K_{ms}^{\Gamma} \\
K_{sm}^{\Gamma} & K_{slave} + K_{ss}^{\Gamma}
\end{bmatrix}.
```

This is the direct answer to "how do I write contact?": bulk terms are assembled
as usual in Gridap, the contact coupling is assembled from its own weak form,
and both are inserted into the same block system.

Current limitation: the Nitsche low-level assembly shown here still assumes that
all fields live on the same background discrete model. A true separate-model or
nonmatching-facet Nitsche path, like `skfem-example/nitsche.py`, is not yet
implemented.

### High-level: grouped contact API

If you do not want to write the contact weak form every time, the same contact
coupling can be produced through the grouped API.

```julia
master_bdry = contact_boundary(master_model; tags="right", degree=2)
slave_bdry  = contact_boundary(slave_model;  tags="left",  degree=2)

master = contact_side(:master, Umaster, Vmaster, master_bdry; role=:master)
slave = contact_side(:slave, Uslave, Vslave, slave_bdry; role=:slave)

pair = contact_pair(
  name=:contact,
  master=master,
  slave=slave,
  method=:penalty,
  gap=0.05,
)

group = contact_group(:contacts, [pair])
contrib = assemble_contact(group, (; penalty=NitscheAssembler(gamma=10.0, theta=1.0, h=0.25)))

builder = CoupledSystemBuilder()
register_block!(builder, :master, num_free_dofs(Vmaster))
register_block!(builder, :slave, num_free_dofs(Vslave))
add_structural_block!(builder, :master, :master, Kmaster)
add_structural_block!(builder, :slave, :slave, Kslave)
add_structural_rhs!(builder, :master, fmaster)
add_structural_rhs!(builder, :slave, fslave)
add_contact!(builder, contrib)

system = build_system(builder)
```

This is the same pattern as the low-level version, but the package supplies the
contact weak form and packages the result as a contact contribution.

### Multiplier variant

The same split applies to multiplier contact:

- bulk terms are still standard Gridap forms
- contact adds a third block `:lambda`
- low-level assembly uses `assemble_contact_constraint_operators(...)`
- high-level assembly uses `contact_pair(..., method=:multiplier, multiplier=...)`

```julia
master_mortar = mortar_multiplier_boundary(master_model; tags="right", degree=2, order=0)

pair = contact_pair(
  name=:contact,
  master=master,
  slave=slave,
  method=:multiplier,
  gap=0.05,
  multiplier=(; M=master_mortar.M, N=master_mortar.N, block=:lambda),
)

group = contact_group(:contacts, [pair])
contrib = assemble_contact(group, (; multiplier=MortarAssembler(penalty=10.0, dual_order=0)))
```

Use `update_contact_state(...)` when the multiplier contact needs an augmented
Lagrangian state update from the current trial fields.

## Package layout

- `src/GridapContact.jl`: package entry point
- `src/blocks.jl`: block matrix/vector helpers for multi-body systems
- `src/assemblers/nitsche.jl`: Nitsche scaffold
- `src/assemblers/mortar.jl`: Mortar scaffold
- `src/assemblers/interface.jl`: common assembler interface
- `test/runtests.jl`: minimal unit tests

## Development commands

Run tests:

```bash
./run_julia.sh --project=. -e 'using Pkg; Pkg.test()'
```

Open package REPL-like session:

```bash
./run_julia.sh --project=. -e 'using GridapContact'
```

Run the standalone `scikit-fem` comparison probe:

```bash
python skfem-contact.py
```

This is currently a developer-side reference for nonmatching-facet tied-contact assembly, not a required CI test.

Run the Gridap-side two-body Nitsche scalar benchmark:

```bash
./run_julia.sh gridap-nitsche-two-body.jl
```

This benchmark is aligned with the current scalar H1 Nitsche API and reports matrix symmetry, residual norm, and interface jump.

## Next implementation guide

See:

- `docs/ASSEMBLER_ROADMAP.md`
- `docs/OVERLAP_USAGE.md`

## Nitsche boundary assembly API (implemented)

```julia
using Gridap
using GridapContact

model = CartesianDiscreteModel((0,1,0,1),(4,4))
reffe = ReferenceFE(lagrangian,Float64,1)
V = TestFESpace(model,reffe)
U = TrialFESpace(V)

Ω = Triangulation(model)
bdry = contact_boundary(model; degree=2)  # returns Γ, dΓ, nΓ
Γ, dΓ = bdry.Γ, bdry.dΓ
dΩ = Measure(Ω,2)

asm = NitscheAssembler(gamma=20.0,theta=1.0,h=0.25)
A = assemble_matrix((u,v)->∫(∇(u)⋅∇(v))*dΩ,U,V) + assemble_contact_matrix(asm,U,V,Γ,dΓ)
b = assemble_vector(v->∫(0.0*v)*dΩ,V) + assemble_contact_vector(asm,V,Γ,dΓ,x->x[1]+x[2])
```

Custom weak form (Gridap-style):

```julia
βΓ = CellField((asm.params.gamma/asm.params.h) ./ get_array(∫(1)*dΓ), Γ)
custom_form(u,v,n,p) = βΓ*u*v - (∇(u)⋅n)*v - p.theta*(∇(v)⋅n)*u
AΓ = assemble_contact_matrix(custom_form,U,V,Γ,dΓ; params=asm.params)
```

Two-body interface coupling:

```julia
V1 = TestFESpace(model,reffe)
U1 = TrialFESpace(V1)
V2 = TestFESpace(model,reffe)
U2 = TrialFESpace(V2)

blocks = assemble_contact_blocks(asm,U1,V1,U2,V2,Γ,dΓ) # K11, K12, K21, K22
KΓ = assemble_contact_matrix(asm,U1,V1,U2,V2,Γ,dΓ)     # full 2-body interface matrix
```

Nonlinear iteration scaffold with frozen active set:

```julia
uh1 = FEFunction(U1, zeros(num_free_dofs(U1)))
uh2 = FEFunction(U2, zeros(num_free_dofs(U2)))

Kt = assemble_contact_tangent(asm,U1,V1,U2,V2,Γ,dΓ; active=1.0)
rt = assemble_contact_residual(asm,uh1,uh2,V1,V2,Γ,dΓ,0.0; active=1.0)
```

## Mortar block assembly API (implemented)

```julia
using Gridap
using GridapContact

model = CartesianDiscreteModel((0,1,0,1),(4,4))
V = TestFESpace(model,ReferenceFE(lagrangian,Float64,1))
U = TrialFESpace(V)

Γ = BoundaryTriangulation(model)
dΓ = Measure(Γ,2)
spaces = mortar_multiplier_space(Γ; order=0) # P0 multiplier mesh/space
N = spaces.N
M = spaces.M

asm = MortarAssembler(penalty=10.0,dual_order=0)
blocks = assemble_mortar_blocks(asm,U,V,M,N,Γ,dΓ)   # Kuu, Kuλ, Kλu, Kλλ
K = assemble_contact_matrix(asm,U,V,M,N,Γ,dΓ)        # full mixed matrix
```

Boundary helper for multiplier setup:

```julia
mortar = mortar_multiplier_boundary(model; degree=2, order=0)
Γ, dΓ = mortar.Γ, mortar.dΓ
M, N = mortar.M, mortar.N
```

Explicit master/slave geometry:

```julia
geo = mortar_contact_geometry(master_model, slave_model; degree=2)
mortar = mortar_multiplier_geometry(geo; order=0)
gap = mortar_contact_gap_geometry(uh_slave, uh_master, geo, mortar.M, mortar.N; gap=0.0)
```

Supermesh API boundary:

```julia
super = mortar_supermesh(geo; mode=:slave_fallback)
mortar = mortar_multiplier_supermesh(super; order=0)
gap = mortar_contact_gap_supermesh(uh_slave, uh_master, super, mortar.M, mortar.N; gap=0.0)
```

Augmented Lagrangian scaffold:

```julia
uh = FEFunction(U, zeros(num_free_dofs(U)))
λh = FEFunction(M, zeros(num_free_dofs(M)))

K = assemble_augmented_mortar_matrix(asm,U,V,M,N,Γ,dΓ)
r = assemble_augmented_mortar_residual(asm,uh,λh,V,N,Γ,dΓ,0.0)

λnew = update_mortar_multiplier(asm, λold, gap)
```

Projected gap update on the multiplier mesh:

```julia
gap = evaluate_mortar_gap(uh, M, N, Γ, dΓ, 0.0)
λnew = update_mortar_multiplier(asm, λold, uh, M, N, Γ, dΓ, 0.0)
```

Contact-oriented AL state update:

```julia
gap = evaluate_mortar_contact_gap(uh_slave, uh_master, M, N, Γ, dΓ; gap=0.0)
λnew = update_mortar_contact_multiplier(asm, λold, uh_slave, uh_master, M, N, Γ, dΓ; gap=0.0)
state = update_mortar_al_state(asm, λold, uh_slave, uh_master, M, N, Γ, dΓ; gap=0.0)
```

## Block system helpers (implemented)

```julia
using GridapContact

Kblk = block_matrix((K11, K12), (K21, K22))
K = assemble_blocks(Kblk)

rblk = block_vector(r1, r2)
r = assemble_blocks(rblk)
```

## Coupled system assembly API (implemented)

```julia
builder = CoupledSystemBuilder()
register_block!(builder, :master, num_free_dofs(V1))
register_block!(builder, :slave, num_free_dofs(V2))

add_structural_block!(builder, :master, :master, Kmm)
add_structural_block!(builder, :slave, :slave, Kss)
add_structural_rhs!(builder, :master, fm)
add_structural_rhs!(builder, :slave, fs)

ops = assemble_contact_penalty_operators(asm, U1, V1, U2, V2, Γ, dΓ)
add_contact!(builder, ops; master=:master, slave=:slave)

system = build_system(builder)
sol = build_and_solve(builder; dirichlet=Dict(:master => ([1], [0.0])))
```

Constraint-family assembly:

```julia
ops_mortar = assemble_contact_constraint_operators(
  asm_mortar, U_master, V_master, U_slave, V_slave, M, N, Γ, dΓ;
  g=0.0,
)
add_contact!(builder_kkt, ops_mortar; master=:master, slave=:slave, multiplier=:lambda)
```

## Grouped contact workflow (implemented)

The grouped wrapper API is the current public entrypoint for managing multiple
contacts without manual pair-by-pair builder routing.

Independent grouped penalty contact:

```julia
master_a = contact_side(:master_a, Uma, Vma, bdry_a; role=:master)
slave_a = contact_side(:slave_a, Usa, Vsa, bdry_a; role=:slave)
master_b = contact_side(:master_b, Umb, Vmb, bdry_b; role=:master)
slave_b = contact_side(:slave_b, Usb, Vsb, bdry_b; role=:slave)

pair_a = contact_pair(name=:pair_a, master=master_a, slave=slave_a, method=:penalty, gap=1.0)
pair_b = contact_pair(name=:pair_b, master=master_b, slave=slave_b, method=:penalty, gap=0.5)

group = contact_group(:contact, [pair_a, pair_b]; resolution=:independent)
contrib = assemble_contact(group, (; penalty=asm_penalty))
add_contact!(builder, contrib)
```

Independent grouped multiplier contact:

```julia
pair_ma = contact_pair(
  name=:pair_ma,
  master=master_a,
  slave=slave_a,
  method=:multiplier,
  gap=0.0,
  multiplier=(; M=Ma, N=Na, block=:lambda_a),
)
pair_mb = contact_pair(
  name=:pair_mb,
  master=master_b,
  slave=slave_b,
  method=:multiplier,
  gap=0.0,
  multiplier=(; M=Mb, N=Nb, block=:lambda_b),
)

group_m = contact_group(:contact_m, [pair_ma, pair_mb]; resolution=:independent)
state_m = update_contact_state(
  group_m,
  nothing,
  [
    (; uh_slave=uh_slave_a, uh_master=uh_master_a),
    (; uh_slave=uh_slave_b, uh_master=uh_master_b),
  ];
  assembler=asm_mortar,
)
contrib_m = assemble_contact(group_m, (; multiplier=asm_mortar); state=state_m)
add_contact!(builder, contrib_m)
```

One-to-many grouped multiplier contact:

```julia
slave = contact_side(:slave, Uslave, Vslave, bdry; role=:slave)
master_1 = contact_side(:master_1, Um1, Vm1, bdry; role=:master)
master_2 = contact_side(:master_2, Um2, Vm2, bdry; role=:master)

group_otm = contact_group(
  :otm,
  [
    contact_pair(name=:c1, master=master_1, slave=slave, method=:multiplier, gap=0.0,
                 multiplier=(; M=M1, N=N1, block=:lambda_1)),
    contact_pair(name=:c2, master=master_2, slave=slave, method=:multiplier, gap=0.0,
                 multiplier=(; M=M2, N=N2, block=:lambda_2)),
  ];
  resolution=:one_to_many,
)

state_otm = update_contact_state(
  group_otm,
  nothing,
  [
    (; uh_slave=uhs, uh_master=uhm1),
    (; uh_slave=uhs, uh_master=uhm2),
  ];
  assembler=asm_mortar,
  strategy=:max_gap,
)
contrib_otm = assemble_contact(group_otm, (; multiplier=asm_mortar); state=state_otm)
add_contact!(builder, contrib_otm)
```

Compatibility note: the primary grouped API types are `ContactSide`, `ContactPair`, and `ContactGroup`. The older `...Spec` names remain available as compatibility aliases.

Prepared workflow scaffold:

```julia
prepared = prepare(group_m)
state0 = initialize_contact_state(prepared)
state1 = update_contact_state(
  prepared,
  state0,
  [
    (; uh_slave=uh_slave_a, uh_master=uh_master_a),
    (; uh_slave=uh_slave_b, uh_master=uh_master_b),
  ];
  assembler=asm_mortar,
)
contrib = assemble_contact(prepared, (; multiplier=asm_mortar); state=state1)
```

Current state-update note:

- multiplier contact has grouped state support through `ContactGroupState` and
  `update_contact_state(...)`
- `resolution=:one_to_many` stores winner-resolution data in the grouped state
  for multiplier contact
- penalty contact now has a scaffold grouped state path returning per-pair
  `(; gap, active)` state
- penalty contact does not yet implement a true nonlinear active-set update or
  winner-resolution object
