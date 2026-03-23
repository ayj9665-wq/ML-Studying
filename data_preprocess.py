import pandas as pd
import time
from data_processing import get_smiles_from_name # 이전 스텝에서 만든 함수 가져오기

def prepare_dataset(input_csv, output_csv):
    print(f"'{input_csv}' 파일을 읽어오는 중...")
    df = pd.read_csv(input_csv)
    
    smiles_list = []
    total = len(df)
    
    print("PubChem API를 통해 화합물 이름을 SMILES로 변환합니다. (시간이 다소 소요됩니다)")
    
    # [수정됨] 이미지 데이터에 맞게 컬럼명을 'Compound'로 변경
    for idx, name in enumerate(df['Compound']):
        smiles = get_smiles_from_name(name)
        smiles_list.append(smiles)
        
        # 진행률 출력
        if (idx + 1) % 50 == 0:
            print(f"진행 상황: {idx + 1} / {total}")
            
        time.sleep(0.2) # API 서버 과부하 방지 (0.2초 대기)
        
    df['SMILES'] = smiles_list
    df.to_csv(output_csv, index=False)
    print(f"완료! '{output_csv}' 파일이 생성되었습니다.")

if __name__ == "__main__":
    # 원본 파일명과 새로 저장할 파일명을 지정하세요.
    prepare_dataset("DILIrank_2.0.csv", "DILIrank_2.0_with_SMILES.csv")