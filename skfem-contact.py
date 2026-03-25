import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import minres, spsolve

import skfem
from skfem import FacetBasis
from skfem.helpers import dot, mul, sym_grad
from skfem.supermeshing import elementwise_quadrature, intersect

from common import (
    assemble_top_pressure_load,
    make_default_meshes,
    make_elasticity_form,
    make_vector_p1_bases,
)

def run_case(total_force=100.0, gamma=20.0):
    mesh_top, mesh_bot = make_default_meshes()
    elem, basis_top, basis_bot = make_vector_p1_bases(mesh_top, mesh_bot)
    a_elastic, E, nu, mu, lam = make_elasticity_form(E=210e9, nu=0.30)

    K1 = a_elastic.assemble(basis_top).tocsr()
    K2 = a_elastic.assemble(basis_bot).tocsr()

    m1t, orig1 = mesh_top.trace("contact", mtype=skfem.MeshTri, project=lambda p: p[[0, 1]])
    m2t, orig2 = mesh_bot.trace("contact", mtype=skfem.MeshTri, project=lambda p: p[[0, 1]])

    m12, t1, t2 = intersect(m1t, m2t)
    quad1 = elementwise_quadrature(m1t, m12, t1)
    quad2 = elementwise_quadrature(m2t, m12, t2)

    fb_top = FacetBasis(mesh_top, elem, facets=orig1[t1], quadrature=quad1)
    fb_bot = FacetBasis(mesh_bot, elem, facets=orig2[t2], quadrature=quad2)

    alpha0 = lam + 2.0 * mu

    @skfem.BilinearForm
    def a_nitsche_tied(u1, u2, v1, v2, w):
        n = w.n

        ju = u1 - u2
        jv = v1 - v2

        eps_u1 = sym_grad(u1)
        eps_u2 = sym_grad(u2)
        eps_v1 = sym_grad(v1)
        eps_v2 = sym_grad(v2)

        t1 = 2.0 * mu * mul(eps_u1, n) + lam * np.trace(eps_u1) * n
        t2 = 2.0 * mu * mul(eps_u2, n) + lam * np.trace(eps_u2) * n
        s1 = 2.0 * mu * mul(eps_v1, n) + lam * np.trace(eps_v1) * n
        s2 = 2.0 * mu * mul(eps_v2, n) + lam * np.trace(eps_v2) * n

        penalty = gamma * alpha0 / w.h

        return (
            penalty * dot(ju, jv)
            - 0.5 * dot(t1 + t2, jv)
            - 0.5 * dot(s1 + s2, ju)
        )

    B = skfem.asm(a_nitsche_tied, fb_top * fb_bot).tocsr()
    K = sp.bmat([[K1, None], [None, K2]], format="csr") + B

    F_top, area, pressure = assemble_top_pressure_load(mesh_top, elem, total_force=total_force)

    F = np.zeros(K.shape[0])
    F[:basis_top.N] = F_top

    D_bot = basis_bot.get_dofs("dirichlet").all()
    D = D_bot + basis_top.N

    Kc, Fc, x0, I = skfem.condense(K, F, D=D)

    try:
        u_red = spsolve(Kc, Fc)
    except Exception:
        u_red, info = minres(Kc, Fc, rtol=1e-10, maxiter=20000)
        if info != 0:
            raise RuntimeError(f"MINRES did not converge, info={info}")

    u = np.zeros(K.shape[0])
    u[I] = u_red

    res = K @ u - F
    free_res = res[I]
    return {
        "mesh_top": mesh_top,
        "mesh_bot": mesh_bot,
        "basis_top": basis_top,
        "K": K,
        "F": F,
        "u": u,
        "pressure": pressure,
        "area": area,
        "residual_norm": np.linalg.norm(res),
        "relative_residual_norm": np.linalg.norm(res) / (np.linalg.norm(F) + 1e-30),
        "free_residual_norm": np.linalg.norm(free_res),
        "relative_free_residual_norm": np.linalg.norm(free_res) / (np.linalg.norm(Fc) + 1e-30),
        "contact_facets_top": len(t1),
        "contact_facets_bot": len(t2),
        "material": {"E": E, "nu": nu, "mu": mu, "lam": lam},
    }


# ----------------------------
# 4) Export combined VTU
# ----------------------------
def export_combined_vtu(mesh_top, mesh_bot, u, basis_top, file_path="combined.vtu"):
    import meshio

    n_top = mesh_top.p.shape[1]
    n_bot = mesh_bot.p.shape[1]
    points = np.vstack([mesh_top.p.T, mesh_bot.p.T])
    cells = [("tetra", np.vstack([mesh_top.t.T, mesh_bot.t.T + n_top]))]

    u_top = u[:basis_top.N].reshape(n_top, 3)
    u_bot = u[basis_top.N:].reshape(n_bot, 3)
    u_all = np.vstack([u_top, u_bot])

    node_tag = np.zeros(n_top + n_bot, dtype=np.int32)
    top_nodes_contact = np.unique(mesh_top.facets[:, mesh_top.boundaries["contact"]])
    bot_nodes_contact = np.unique(mesh_bot.facets[:, mesh_bot.boundaries["contact"]]) + n_top
    node_tag[np.hstack([top_nodes_contact, bot_nodes_contact])] = 1

    bot_nodes_dir = np.unique(mesh_bot.facets[:, mesh_bot.boundaries["dirichlet"]]) + n_top
    node_tag[bot_nodes_dir] = 2

    top_nodes_force = np.unique(mesh_top.facets[:, mesh_top.boundaries["force"]])
    node_tag[top_nodes_force] = 3

    meshio.Mesh(
        points=points,
        cells=cells,
        point_data={"u": u_all, "node_tag": node_tag},
    ).write(file_path)

    print(f"wrote {file_path}")


if __name__ == "__main__":
    result = run_case()
    print("K:", result["K"].shape, "nnz:", result["K"].nnz)
    print("contact facets:", result["contact_facets_top"], result["contact_facets_bot"])
    print("pressure:", result["pressure"], "area:", result["area"])
    print("||res||2 =", result["residual_norm"])
    print("relative ||res||2 / ||F||2 =", result["relative_residual_norm"])
    print("||res_free||2 =", result["free_residual_norm"])
    print("relative ||res_free||2 / ||F_free||2 =", result["relative_free_residual_norm"])
    export_combined_vtu(
        result["mesh_top"],
        result["mesh_bot"],
        result["u"],
        result["basis_top"],
        "tied_contact-nitsche.vtu",
    )
