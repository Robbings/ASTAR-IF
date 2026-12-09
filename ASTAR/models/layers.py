import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ASTAR.utils.ablations import normalize_ablation_set


def Conv1d_with_init(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    raise RuntimeError("activation should be relu/gelu, not {}".format(activation))


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def Attn_tem(heads=8, layers=1, channels=64):
    encoder_layer = TransformerEncoderLayer_QKV(
        d_model=channels, nhead=heads, dim_feedforward=64, activation="gelu"
    )
    return TransformerEncoder_QKV(encoder_layer, num_layers=layers)


class TransformerEncoderLayer_QKV(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super(TransformerEncoderLayer_QKV, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super(TransformerEncoderLayer_QKV, self).__setstate__(state)

    def forward(self, query, key, src, src_mask=None, src_key_padding_mask=None):
        src2 = self.self_attn(query, key, src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class TransformerEncoder_QKV(nn.Module):
    __constants__ = ['norm']

    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder_QKV, self).__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, query, key, src, mask=None, src_key_padding_mask=None):
        output = src
        for mod in self.layers:
            output = mod(query, key, output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
        if self.norm is not None:
            output = self.norm(output)
        return output


class AdaptiveGCN(nn.Module):
    def __init__(self, channels, order=2, include_self=True, device=None, is_adp=False, adj_file=None):
        super().__init__()
        self.order = order
        self.include_self = include_self
        c_in = channels
        c_out = channels
        self.support_len = 2
        self.is_adp = is_adp
        if is_adp:
            self.support_len += 1

        c_in = (order * self.support_len + (1 if include_self else 0)) * c_in
        self.mlp = nn.Conv2d(c_in, c_out, kernel_size=1)

    def forward(self, x, base_shape, support_adp):
        B, channel, K, L = base_shape
        if K == 1:
            return x
        if self.is_adp:
            nodevec1 = support_adp[-1][0]
            nodevec2 = support_adp[-1][1]
            support = support_adp[:-1]
        else:
            support = support_adp
        x = x.reshape(B, channel, K, L).permute(0, 3, 1, 2).reshape(B * L, channel, K)
        if x.dim() < 4:
            squeeze = True
            x = torch.unsqueeze(x, -1)
        else:
            squeeze = False
        out = [x] if self.include_self else []
        if (type(support) is not list):
            support = [support]
        if self.is_adp:
            adp = F.softmax(F.relu(torch.mm(nodevec1, nodevec2)), dim=1)
            support = support + [adp]
        for a in support:
            x1 = torch.einsum('ncvl,wv->ncwl', (x, a)).contiguous()
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = torch.einsum('ncvl,wv->ncwl', (x1, a)).contiguous()
                out.append(x2)
                x1 = x2
        out = torch.cat(out, dim=1)
        out = self.mlp(out)
        if squeeze:
            out = out.squeeze(-1)
        out = out.reshape(B, L, channel, K).permute(0, 2, 3, 1).reshape(B, channel, K * L)
        return out


class TemporalLearning(nn.Module):
    def __init__(self, channels, nheads, is_cross=True):
        super().__init__()
        self.is_cross = is_cross
        self.time_layer = Attn_tem(heads=nheads, layers=1, channels=channels)

    def forward(self, y, base_shape, itp_y=None):
        B, channel, K, L = base_shape
        if L == 1:
            return y
        y = y.reshape(B, channel, K, L).permute(0, 2, 1, 3).reshape(B * K, channel, L)
        v = y.permute(2, 0, 1)
        y = self.time_layer(v, v, v).permute(1, 2, 0)
        y = y.reshape(B, K, channel, L).permute(0, 2, 1, 3).reshape(B, channel, K * L)
        return y


def default(val, default_val):
    return val if val is not None else default_val


def init_(tensor):
    dim = tensor.shape[-1]
    std = 1 / math.sqrt(dim)
    tensor.uniform_(-std, std)
    return tensor


class Attn_spa(nn.Module):
    def __init__(self, dim, seq_len, k=256, heads=8, dim_head=None, one_kv_head=False, share_kv=False, dropout=0.):
        super().__init__()
        assert (dim % heads) == 0, 'dimension must be divisible by the number of heads'

        self.seq_len = seq_len
        self.k = k
        self.heads = heads

        dim_head = default(dim_head, dim // heads)
        self.dim_head = dim_head

        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)

        kv_dim = dim_head if one_kv_head else (dim_head * heads)
        self.to_k = nn.Linear(dim, kv_dim, bias=False)
        self.proj_k = nn.Parameter(init_(torch.zeros(seq_len, k)))

        self.share_kv = share_kv
        if not share_kv:
            self.to_v = nn.Linear(dim, kv_dim, bias=False)
            self.proj_v = nn.Parameter(init_(torch.zeros(seq_len, k)))

        self.dropout = nn.Dropout(dropout)
        self.to_out = nn.Linear(dim_head * heads, dim)

    def forward(self, x, itp_x=None, **kwargs):
        b, n, d, d_h, h, k = *x.shape, self.dim_head, self.heads, self.k

        v_len = n if itp_x is None else itp_x.shape[1]
        assert v_len == self.seq_len, f'the sequence length of the values must be {self.seq_len} - {v_len} given'

        q_input = x if itp_x is None else itp_x
        queries = self.to_q(q_input)
        proj_seq_len = lambda args: torch.einsum('bnd,nk->bkd', *args)

        k_input = x if itp_x is None else itp_x
        v_input = x

        keys = self.to_k(k_input)
        values = self.to_v(v_input) if not self.share_kv else keys
        kv_projs = (self.proj_k, self.proj_v if not self.share_kv else self.proj_k)

        keys, values = map(proj_seq_len, zip((keys, values), kv_projs))

        queries = queries.reshape(b, n, h, -1).transpose(1, 2)

        merge_key_values = lambda t: t.reshape(b, k, -1, d_h).transpose(1, 2).expand(-1, h, -1, -1)
        keys, values = map(merge_key_values, (keys, values))

        dots = torch.einsum('bhnd,bhkd->bhnk', queries, keys) * (d_h ** -0.5)
        attn = dots.softmax(dim=-1)
        attn = self.dropout(attn)
        out = torch.einsum('bhnk,bhkd->bhnd', attn, values)

        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class SpatialBranchFusion(nn.Module):
    def __init__(
        self,
        channels,
        nheads,
        target_dim,
        order,
        include_self,
        device,
        adj_file,
        proj_t,
        is_cross=True,
        ablation_mode=None,
        is_adp=False,
        enable_anchor_residual=False,
        anchor_model_dim=None,
        use_spatial_attn=True,
    ):
        super().__init__()
        self.is_cross = is_cross
        self.enable_anchor_residual = enable_anchor_residual
        self.use_spatial_attn = bool(use_spatial_attn)
        self.GCN = AdaptiveGCN(
            channels,
            order=order,
            include_self=include_self,
            device=device,
            is_adp=is_adp,
            adj_file=adj_file,
        )
        self.attn = (
            Attn_spa(dim=channels, seq_len=target_dim, k=proj_t, heads=nheads)
            if self.use_spatial_attn
            else None
        )
        self.norm1_local = nn.GroupNorm(4, channels)
        self.norm1_attn = nn.GroupNorm(4, channels) if self.use_spatial_attn else None

        # Anchor residual branch (E2E fusion, optional)
        self.anchor_signal_proj = None
        if enable_anchor_residual and anchor_model_dim is not None:
            self.anchor_signal_proj = nn.Linear(anchor_model_dim, channels)
            self.anchor_signal_norm = nn.GroupNorm(4, channels)
            self.branch_gate_anchor_res = nn.Parameter(torch.tensor(0.0))

        self.ff_linear1 = nn.Linear(channels, channels * 2)
        self.ff_linear2 = nn.Linear(channels * 2, channels)
        self.norm2 = nn.GroupNorm(4, channels)
        self.ablation_tags = normalize_ablation_set(ablation_mode)

        # Gated branch fusion
        self.branch_gate_gcn = nn.Parameter(torch.tensor(1.0))
        if self.use_spatial_attn:
            self.branch_gate_attn = nn.Parameter(torch.tensor(1.0))

    def forward(self, y, base_shape, support, anchor_signal=None):
        B, channel, K, L = base_shape
        y_in1 = y

        # GCN branch
        y_local = None
        if "no_gcn" not in self.ablation_tags:
            y_local = self.GCN(y_in1, base_shape, support)
            y_local = self.norm1_local(y_in1 + y_local)

        # Attention branch
        y_attn = None
        if self.use_spatial_attn and "no_attn" not in self.ablation_tags:
            y_attn_ = y_in1.reshape(B, channel, K, L).permute(0, 3, 1, 2).reshape(B * L, channel, K)
            y_attn_ = self.attn(y_attn_.permute(0, 2, 1)).permute(0, 2, 1)
            y_attn_ = y_attn_.reshape(B, L, channel, K).permute(0, 2, 3, 1).reshape(B, channel, K * L)
            y_attn = self.norm1_attn(y_in1 + y_attn_)

        # Anchor residual branch (E2E fusion)
        y_anchor_res = None
        if anchor_signal is not None and self.anchor_signal_proj is not None:
            y_anchor_res = self.anchor_signal_norm(y_in1 + anchor_signal)

        # Gated branch fusion
        gates = []
        branches = []
        if y_local is not None:
            branches.append(y_local)
            gates.append(F.softplus(self.branch_gate_gcn))
        if y_attn is not None:
            branches.append(y_attn)
            gates.append(F.softplus(self.branch_gate_attn))
        if y_anchor_res is not None:
            branches.append(y_anchor_res)
            gates.append(F.softplus(self.branch_gate_anchor_res))

        if len(branches) > 0:
            gate_sum = sum(gates) + 1e-6
            y_in2 = sum(g / gate_sum * b for g, b in zip(gates, branches))
        else:
            y_in2 = y_in1

        # FFN
        y_ff = F.relu(self.ff_linear1(y_in2.permute(0, 2, 1)))
        y_ff = self.ff_linear2(y_ff).permute(0, 2, 1)
        y = self.norm2(y_in2 + y_ff)

        return y


class SpatialLearning(nn.Module):
    def __init__(
        self,
        channels,
        nheads,
        target_dim,
        order,
        include_self,
        device,
        adj_file,
        proj_t,
        is_cross,
        ablation_mode=None,
        is_adp=False,
        enable_anchor_residual=False,
        anchor_model_dim=None,
        use_spatial_attn=True,
    ):
        super().__init__()
        self.is_cross = is_cross
        self.feature_layer = SpatialBranchFusion(
            channels, nheads=nheads, order=order, target_dim=target_dim,
            include_self=include_self, device=device, adj_file=adj_file,
            proj_t=proj_t, is_cross=is_cross, ablation_mode=ablation_mode,
            is_adp=is_adp,
            enable_anchor_residual=enable_anchor_residual,
            anchor_model_dim=anchor_model_dim,
            use_spatial_attn=use_spatial_attn)

    def forward(self, y, base_shape, support, anchor_signal=None):
        B, channel, K, L = base_shape
        if K == 1:
            return y
        y = self.feature_layer(
            y,
            base_shape,
            support,
            anchor_signal=anchor_signal,
        )
        return y
