"""
Verify EXACT mathematical equivalence (forward + backward gradients) between:
  (A) Untouched original vgod-github/my_model.py (NeiVar + Recon(GIN) via PyG MessagePassing)
  (B) Memory-efficient exact sparse matrix multiplication (torch.sparse.mm) + variance identity:
        var_i = mean_{j in N(i)} ||h_j||_2^2 - ||mean_{j in N(i)} h_j||_2^2
      Using the EXACT same parameter tensors of NeiVar and Recon(GIN) (zero architectural change!).
Also checks torch.sparse.mm autograd support and current system RAM.
"""
import os
import sys
import psutil
import torch
import torch_geometric.utils as pyg_utils
from torch_geometric.nn import GIN

BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
sys.path.insert(0, os.path.join(BASE_DIR, "vgod-github"))
from my_model import NeiVar, Recon  # noqa: E402

vm = psutil.virtual_memory()
print(f"RAM total={vm.total/1e9:.2f} GB | avail={vm.available/1e9:.2f} GB | used={vm.percent}%")

# Inspect PyG GIN(128, 128, 2)
g_ref = GIN(128, 128, 2)
print("GIN(128, 128, 2):", g_ref)
print("  act:", g_ref.act, "act_first:", g_ref.act_first, "norm:", g_ref.norm)
for i, c in enumerate(g_ref.convs):
    print(f"  conv[{i}] eps={c.eps.item()} aggr={c.aggr} nn={c.nn}")


def make_sparse_adj_and_rw(edge_index, num_nodes):
    """Build exact transposed COO/CSR binary adjacency A^T (row=dst, col=src) so A^T @ h sums x_j into i."""
    src, dst = edge_index[0], edge_index[1]
    deg = torch.zeros(num_nodes, dtype=torch.float32)
    deg.index_add_(0, dst, torch.ones(src.numel(), dtype=torch.float32))
    # Row-normalized values for MeanConv: 1 / deg[dst]
    vals_sum = torch.ones(src.numel(), dtype=torch.float32)
    vals_mean = torch.where(deg[dst] > 0, 1.0 / torch.clamp(deg[dst], min=1.0), torch.zeros_like(vals_sum))
    idx = torch.stack([dst, src], dim=0)
    adj_sum = torch.sparse_coo_tensor(idx, vals_sum, (num_nodes, num_nodes)).coalesce()
    adj_mean = torch.sparse_coo_tensor(idx, vals_mean, (num_nodes, num_nodes)).coalesce()
    return adj_sum, adj_mean, deg


def neivar_exact_spmm(struct_model, x, adj_mean, deg):
    h = struct_model.lin(x)
    h = h / torch.norm(h, dim=-1, keepdim=True)
    # mean_i = mean_{j in N(i)} h_j
    mean_h = torch.sparse.mm(adj_mean, h)
    # Exact algebraic variance identity:
    #   sum_c mean_j (h_{j,c} - mean_{i,c})^2 = mean_j (||h_j||^2) - ||mean_i||^2
    # Since ||h_j||^2 == 1 for every node j, for any node with deg[i] > 0, mean_j ||h_j||^2 == 1.
    # For isolated nodes (deg[i] == 0), variance is 0.
    h_sq_norm = torch.sum(h * h, dim=-1, keepdim=True)
    mean_sq_norm = torch.sparse.mm(adj_mean, h_sq_norm).squeeze(-1)
    norm_mean_sq = torch.sum(mean_h * mean_h, dim=-1)
    var = mean_sq_norm - norm_mean_sq
    return torch.clamp(var, min=0.0)


def recon_exact_spmm(context_model, x, adj_sum):
    h = context_model.lin(x)
    h = h / torch.norm(h, dim=-1, keepdim=True)
    gin = context_model.gnn
    # Exact step-by-step execution of PyG GIN(128, 128, 2) using spmm instead of (E, 128) message tensor
    for i in range(gin.num_layers):
        conv = gin.convs[i]
        nbr_sum = torch.sparse.mm(adj_sum, h)
        out = nbr_sum + (1.0 + conv.eps) * h
        h = conv.nn(out)
        if i != gin.num_layers - 1:
            if gin.norm is not None:
                h = gin.norms[i](h)
            if gin.act is not None:
                h = gin.act(h)
    recon_x = context_model.lin2(h)
    return torch.sum(torch.square(x - recon_x), dim=-1)


def test_equivalence():
    torch.manual_seed(42)
    N, E, F_dim, emb_dim = 500, 4000, 14, 128
    x = torch.randn(N, F_dim)
    u = torch.randint(0, N, (E // 2,))
    v = torch.randint(0, N, (E // 2,))
    mask = u != v
    u, v = u[mask], v[mask]
    ei = torch.stack([torch.cat([u, v]), torch.cat([v, u])], dim=0)
    ei = pyg_utils.coalesce(ei, num_nodes=N)
    ei = pyg_utils.add_self_loops(ei, num_nodes=N)[0]

    # Note: Test also on a graph with some isolated nodes (no self-loops? train_sep adds self-loops)
    s_orig = NeiVar(F_dim, emb_dim)
    s_spmm = NeiVar(F_dim, emb_dim)
    s_spmm.load_state_dict(s_orig.state_dict())

    c_orig = Recon(F_dim, emb_dim, GIN)
    c_spmm = Recon(F_dim, emb_dim, GIN)
    c_spmm.load_state_dict(c_orig.state_dict())

    adj_sum, adj_mean, deg = make_sparse_adj_and_rw(ei, N)

    # 1. NeiVar forward & backward
    y_so = s_orig(x, ei)
    y_ss = neivar_exact_spmm(s_spmm, x, adj_mean, deg)
    fwd_diff_s = (y_so - y_ss).abs().max().item()
    y_so.mean().backward()
    y_ss.mean().backward()
    grad_diff_s = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(s_orig.parameters(), s_spmm.parameters()))
    print(f"\n[NeiVar] max fwd diff = {fwd_diff_s:.3e} | max grad diff = {grad_diff_s:.3e}")

    # 2. Recon forward & backward
    y_co = c_orig(x, ei)
    y_cs = recon_exact_spmm(c_spmm, x, adj_sum)
    fwd_diff_c = (y_co - y_cs).abs().max().item()
    y_co.mean().backward()
    y_cs.mean().backward()
    grad_diff_c = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(c_orig.parameters(), c_spmm.parameters()) if p1.grad is not None)
    print(f"[Recon ] max fwd diff = {fwd_diff_c:.3e} | max grad diff = {grad_diff_c:.3e}")

    assert fwd_diff_s < 1e-5 and grad_diff_s < 1e-5, "NeiVar mismatch!"
    assert fwd_diff_c < 1e-4 and grad_diff_c < 1e-4, "Recon mismatch!"
    print("\nEXACT MATHEMATICAL EQUIVALENCE VERIFIED (forward + gradients match original VGOD!)")


if __name__ == "__main__":
    test_equivalence()
