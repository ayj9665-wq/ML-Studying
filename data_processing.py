import urllib.request
import urllib.parse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from rdkit import Chem
from rdkit.Chem import AllChem, BRICS

def get_smiles_from_name(name):
    """사용자 입력(이름)을 PubChem API를 통해 SMILES로 변환"""
    try:
        # 이미 SMILES 형식으로 입력되었는지 확인 (RDKit 파싱 성공 여부)
        if Chem.MolFromSmiles(name) is not None:
            return name
            
        # 화합물 이름인 경우 PubChem API 호출
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{urllib.parse.quote(name)}/property/CanonicalSMILES/txt"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req) as response:
            smiles = response.read().decode('utf-8').strip()
            return smiles
    except Exception:
        return None

class MoleculeProcessor:
    def __init__(self, fp_radius=2, fp_bits=1024, max_fragments=10):
        self.fp_radius = fp_radius
        self.fp_bits = fp_bits
        self.max_fragments = max_fragments

    def get_global_fingerprint(self, mol):
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.fp_radius, nBits=self.fp_bits)
        return np.array(fp)

    def get_local_substructures(self, mol):
        fragments = BRICS.BRICSDecompose(mol)
        frag_vectors = []
        for frag_smiles in fragments:
            frag_mol = Chem.MolFromSmiles(frag_smiles)
            if frag_mol:
                frag_fp = AllChem.GetMorganFingerprintAsBitVect(frag_mol, 2, nBits=128)
                frag_vectors.append(np.array(frag_fp))
        
        if len(frag_vectors) < self.max_fragments:
            pad_length = self.max_fragments - len(frag_vectors)
            frag_vectors.extend([np.zeros(128)] * pad_length)
        else:
            frag_vectors = frag_vectors[:self.max_fragments]
            
        return np.array(frag_vectors)

    def process_smiles(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return None, None
        return self.get_global_fingerprint(mol), self.get_local_substructures(mol)

class DILIDataset(Dataset):
    def __init__(self, csv_file, processor):
        """
        SMILES 컬럼이 추가된 전처리 완료 CSV 파일을 로드합니다.
        """
        self.data = pd.read_csv(csv_file)
        self.processor = processor
        
        self.valid_data = []
        print("데이터셋 전처리 중... (손상된 SMILES 및 Ambiguous 클래스 필터링)")
        
        for idx, row in self.data.iterrows():
            smiles = row['SMILES']
            label_str = str(row['vDILI-Concern'])
            
            # API 변환 실패 등으로 SMILES가 없는 경우 스킵
            if pd.isna(smiles):
                continue
                
            # [수정됨] 대소문자 혼용(vMOST, vMost 등) 오류를 방지하기 위해 소문자로 변환하여 체크
            label_str_lower = label_str.lower()
            mapped_label = -1
            
            if 'no-dili' in label_str_lower:
                mapped_label = 0
            elif 'less-dili' in label_str_lower:
                mapped_label = 1
            elif 'most-dili' in label_str_lower:
                mapped_label = 2
            else:
                # 'Ambiguous-DILI-concern' 등은 분류가 모호하므로 학습에서 제외
                continue 
                
            # RDKit에서 읽을 수 있는 유효한 구조인지 최종 확인
            if Chem.MolFromSmiles(smiles):
                self.valid_data.append((smiles, mapped_label))
                
        print(f"총 {len(self.valid_data)}개의 유효한 학습 데이터를 로드했습니다.")

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, idx):
        smiles, label = self.valid_data[idx]
        v_fp, v_sub = self.processor.process_smiles(smiles)
        
        return torch.tensor(v_fp, dtype=torch.float32), \
               torch.tensor(v_sub, dtype=torch.float32), \
               torch.tensor(label, dtype=torch.long)