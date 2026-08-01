"""
CLAM (Clustering-Constrained Attention MIL) Model Tanımı
Lu et al. 2021 — Colab kodlarından birebir aktarılmıştır.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttention(nn.Module):
    """
    Kapılı Çift Kollu Dikkat Katmanı.
    Her sınıfın kendine ait bağımsız dikkat kafası bulunur.
    """

    def __init__(self, embed_dim=512, hidden_dim=256, num_classes=5):
        super().__init__()
        self.V = nn.Linear(embed_dim, hidden_dim)
        self.U = nn.Linear(embed_dim, hidden_dim)
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_dim, 1, bias=False) for _ in range(num_classes)]
        )

    def forward(self, H):
        gate = torch.tanh(self.V(H)) * torch.sigmoid(self.U(H))
        A_raw = torch.cat([h(gate) for h in self.heads], dim=1)
        A = F.softmax(A_raw, dim=0)
        return A, A_raw


class CLAM(nn.Module):
    """
    Clustering-Constrained Attention Multiple Instance Learning.
    Giriş : Bir slaydın tüm patch özellikleri [K, feat_dim]
    Çıkış : [1, num_classes] logit vektörü + dikkat ağırlıkları
    """

    def __init__(
        self,
        feat_dim=2048,
        embed_dim=512,
        hidden_dim=256,
        num_classes=5,
        dropout=0.25,
        k_sample=8,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.k_sample = k_sample

        self.fc1 = nn.Sequential(
            nn.Linear(feat_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.attention = GatedAttention(embed_dim, hidden_dim, num_classes)
        self.classifiers = nn.ModuleList(
            [nn.Linear(embed_dim, 1) for _ in range(num_classes)]
        )
        self.clustering = nn.ModuleList(
            [nn.Linear(embed_dim, 2) for _ in range(num_classes)]
        )

    def forward(self, x, label=None, training=False):
        H = self.fc1(x)
        A, A_raw = self.attention(H)

        slide_reps = [
            torch.mm(A[:, i].unsqueeze(0), H) for i in range(self.num_classes)
        ]
        logits = torch.cat(
            [self.classifiers[i](slide_reps[i]) for i in range(self.num_classes)],
            dim=1,
        )

        cl_logits = cl_labels = None
        if training and label is not None:
            cl_logits, cl_labels = self._clustering(H, A, label)

        return logits, A, cl_logits, cl_labels

    def _clustering(self, H, A, label):
        k = self.k_sample
        cl, lb = [], []
        for i in range(self.num_classes):
            sorted_idx = torch.argsort(A[:, i])
            if i == label:
                idx = torch.cat([sorted_idx[:k], sorted_idx[-k:]])
                lbl = torch.cat([torch.zeros(k), torch.ones(k)]).long().to(H.device)
            else:
                idx = sorted_idx[-k:]
                lbl = torch.zeros(k).long().to(H.device)
            cl.append(self.clustering[i](H[idx]))
            lb.append(lbl)
        return torch.cat(cl), torch.cat(lb)
