import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np          
import xgboost as xgb
from model import DILIPredictor

def train_model(dataloader, model, epochs=50, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for v_fp, v_sub, labels in dataloader:
            v_fp, v_sub, labels = v_fp.float().to(device), v_sub.float().to(device), labels.long().to(device)
            
            optimizer.zero_grad()
            logits, _, _ = model(v_fp, v_sub)
            
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss/len(dataloader):.4f}")
    return model

def extract_features(dataloader, model, device):
    """학습된 PyTorch 모델에서 융합된 피처(fused_features)를 추출합니다."""
    model.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for v_fp, v_sub, labels in dataloader:
            v_fp = v_fp.float().to(device)
            v_sub = v_sub.float().to(device)
            
            # 모델의 세 번째 반환값인 fused_features 만 사용
            _, _, fused_features = model(v_fp, v_sub)
            
            all_features.append(fused_features.cpu().numpy())
            all_labels.append(labels.numpy())
            
    # 전체 배치를 하나의 NumPy 배열로 병합
    X = np.vstack(all_features)
    y = np.concatenate(all_labels)
    
    return X, y

def train_xgboost_classifier(X_train, y_train):
    """추출된 피처를 바탕으로 XGBoost 분류기를 학습시킵니다."""
    print("XGBoost 모델 학습을 시작합니다...")
    
    xgb_model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,                  # No, Less, Most DILI
        eval_metric='mlogloss',
        max_depth=6,                  # 트리의 최대 깊이
        learning_rate=0.05,
        n_estimators=200,             # 트리의 개수
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    xgb_model.fit(X_train, y_train)
    print("XGBoost 학습 완료!")
    
    return xgb_model