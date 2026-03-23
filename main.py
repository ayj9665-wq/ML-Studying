import torch
import numpy as np
from torch.utils.data import DataLoader
from data_processing import MoleculeProcessor, DILIDataset, get_smiles_from_name
from model import DILIPredictor
from train import train_model, extract_features, train_xgboost_classifier
from xai_module import ToxicityXAI

def interactive_prediction(pt_model, xgb_model, processor, device):
    """PyTorch + XGBoost 하이브리드 예측 루프"""
    pt_model.eval()
    classes = ["No-DILI (독성 우려 없음)", "Less-DILI (낮은 독성 우려)", "Most-DILI (높은 간독성 우려)"]
    
    print("\n" + "="*50)
    print("🔥 하이브리드 간독성 예측 시스템 (PyTorch Attention + XGBoost) 활성화 🔥")
    print("SMILES 문자열이나 화합물 이름(예: Ibuprofen)을 입력하세요. ('q'로 종료)")
    print("="*50)

    while True:
        user_input = input("\n> 분자 입력: ").strip()
        
        if user_input.lower() in ['q', 'quit', 'exit']:
            break
        if not user_input: continue

        smiles = get_smiles_from_name(user_input)
        if not smiles:
            print("❌ 유효한 화합물을 찾을 수 없습니다.")
            continue

        v_fp, v_sub = processor.process_smiles(smiles)
        if v_fp is None or v_sub is None:
            print("❌ RDKit 파싱 오류 발생.")
            continue

        # 1. PyTorch 모델을 통한 차원 정렬 및 피처 융합 (Feature Extraction)
        v_fp_tensor = torch.tensor(v_fp, dtype=torch.float32).unsqueeze(0).to(device)
        v_sub_tensor = torch.tensor(v_sub, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            # MLP logits은 무시하고 fused_features만 가져옵니다.
            _, _, fused_features = pt_model(v_fp_tensor, v_sub_tensor)
            extracted_vector = fused_features.cpu().numpy()

        # 2. XGBoost를 통한 최종 예측 (Classification)
        xgb_probs = xgb_model.predict_proba(extracted_vector)[0]
        predicted_class = np.argmax(xgb_probs)
        confidence = xgb_probs[predicted_class] * 100
        
        print(f"✅ 결과: {classes[predicted_class]}")
        print(f"📊 신뢰도(Confidence): {confidence:.2f}%")
        
        # 각 클래스별 확률 출력
        print(f"   [상세 확률] No: {xgb_probs[0]*100:.1f}% | Less: {xgb_probs[1]*100:.1f}% | Most: {xgb_probs[2]*100:.1f}%")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    processor = MoleculeProcessor()
    pt_model = DILIPredictor(num_classes=3).to(device)
    
    csv_path = "DILIrank_2.0_with_SMILES.csv" # 앞서 전처리한 파일
    
    # 1. 데이터 로더 준비
    dataset = DILIDataset(csv_file=csv_path, processor=processor)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=False)
    
    # 2. PyTorch 모델 학습 (Representation Learning)
    print("1단계: PyTorch Attention 모델 학습 (Feature Extractor 최적화)...")
    # pt_model = train_model(dataloader, pt_model, epochs=30, lr=1e-4)
    # torch.save(pt_model.state_dict(), 'dili_pt_extractor.pth')
    
    # (이미 학습된 모델이 있다면 로드)
    # pt_model.load_state_dict(torch.load('dili_pt_extractor.pth'))
    
    # 3. XGBoost 연동 (추출 및 학습)
    print("2단계: 데이터셋 전체 피처 추출 중...")
    X_features, y_labels = extract_features(dataloader, pt_model, device)
    
    print("3단계: XGBoost 모델 훈련 중...")
    xgb_model = train_xgboost_classifier(X_features, y_labels)
    # xgb_model.save_model("dili_xgboost.json") # XGBoost 모델 저장
    
    # 4. 인터랙티브 시스템 실행
    interactive_prediction(pt_model, xgb_model, processor, device)

if __name__ == "__main__":
    main()