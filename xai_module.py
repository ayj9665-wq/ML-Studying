import networkx as nx
import matplotlib.pyplot as plt

class ToxicityXAI:
    def __init__(self, model):
        self.model = model
        
    def analyze_toxicity_bonds(self, v_fp, v_sub, fragments_smiles):
        """
        Post-hoc Analysis: 모델 추론 후 어텐션 로그를 분석하여 
        특정 화학 결합(Substructures)의 기여도를 계산
        """
        self.model.eval()
        import torch
        with torch.no_grad():
            _, attn_logs, _ = self.model(v_fp.unsqueeze(0), v_sub.unsqueeze(0))
            
        # 마지막 레이어의 Attention 가중치 추출 (Sub -> FP 어텐션 기준)
        final_layer_log = attn_logs[-1]
        fp_attn_weights = final_layer_log['fp_attn'].squeeze(0).squeeze(0).cpu().numpy()
        fp_gate_scores = final_layer_log['fp_gate'].squeeze(0).squeeze(0).cpu().numpy()
        
        # 기여도 = Attention Weight * Gate Activation
        # (Gate가 많이 열려있을수록 모델 예측에 적극적으로 반영됨을 의미)
        contribution_scores = fp_attn_weights * fp_gate_scores.mean(axis=-1)
        
        self._visualize_contributions(fragments_smiles, contribution_scores)
        
    def _visualize_contributions(self, fragments, scores):
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(fragments)), scores)
        plt.xticks(range(len(fragments)), fragments, rotation=45)
        plt.title("Substructure Contribution to Hepatotoxicity")
        plt.ylabel("Attention * Gate Score")
        plt.tight_layout()
        plt.show()