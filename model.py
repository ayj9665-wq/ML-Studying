import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedCrossAttentionBlock(nn.Module):
    def __init__(self, d_model, num_heads=4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        # Gating을 위한 Linear 레이어: [H_cross, H_orig]를 입력받아 게이트 값 g 생성
        self.gate_linear = nn.Linear(d_model * 2, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, query, key, value):
        # H_orig 저장
        h_orig = query 
        
        # Cross Attention 수행 -> H_cross
        h_cross, attn_weights = self.cross_attn(query, key, value)
        
        # Gating Mechanism: g = sigmoid(W * [H_cross, H_orig])
        gate_input = torch.cat([h_cross, h_orig], dim=-1)
        g = torch.sigmoid(self.gate_linear(gate_input))
        
        # 융합: g * H_cross + (1-g) * H_orig
        h_fused = g * h_cross + (1 - g) * h_orig
        
        return self.layer_norm(h_fused), attn_weights, g

class DILIPredictor(nn.Module):
    def __init__(self, fp_dim=1024, sub_dim=128, d_model=256, num_fragments=10, num_classes=3):
        super().__init__()
        
        # Dimension Alignment (Linear Projection)
        self.proj_fp = nn.Linear(fp_dim, d_model)
        self.proj_sub = nn.Linear(sub_dim, d_model)
        
        # 3x Bi-CA Stacks
        self.num_layers = 3
        self.fp_to_sub_blocks = nn.ModuleList([GatedCrossAttentionBlock(d_model) for _ in range(self.num_layers)])
        self.sub_to_fp_blocks = nn.ModuleList([GatedCrossAttentionBlock(d_model) for _ in range(self.num_layers)])
        
        # Prediction Stage (Flatten & MLP)
        self.flatten_dim = d_model + (num_fragments * d_model)
        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, v_fp, v_sub):
        # v_fp shape: (batch, fp_dim) -> (batch, 1, fp_dim)
        v_fp = v_fp.unsqueeze(1) 
        
        # Linear Projection
        h_fp = self.proj_fp(v_fp)   # (batch, 1, d_model)
        h_sub = self.proj_sub(v_sub) # (batch, num_fragments, d_model)
        
        attn_logs = []

        # 3x Bi-directional Cross Attention
        for i in range(self.num_layers):
            # FP -> Sub (Query: Sub, Key/Value: FP)
            h_sub, sub_attn, sub_gate = self.fp_to_sub_blocks[i](h_sub, h_fp, h_fp)
            # Sub -> FP (Query: FP, Key/Value: Sub)
            h_fp, fp_attn, fp_gate = self.sub_to_fp_blocks[i](h_fp, h_sub, h_sub)
            
            attn_logs.append({'sub_attn': sub_attn, 'fp_attn': fp_attn, 'fp_gate': fp_gate, 'sub_gate': sub_gate})

        # Flatten & Concatenate
        h_fp_flat = h_fp.view(h_fp.size(0), -1)
        h_sub_flat = h_sub.view(h_sub.size(0), -1)
        
        fused_features = torch.cat([h_fp_flat, h_sub_flat], dim=1)
        
        # Classification (No, Less, Most-DILI)
        logits = self.classifier(fused_features)
        
        return logits, attn_logs, fused_features