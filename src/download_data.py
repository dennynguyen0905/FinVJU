"""Tải dữ liệu FiQA và FinQA vào data/ (khoảng 190 MB), kiểm tra sha256 từng file.

    python src/download_data.py

File đã có và đúng sha256 thì bỏ qua. File đã có nhưng khác thì báo lỗi, không ghi đè.
"""
import hashlib
import sys
import urllib.request

from data import DATA

FIQA = "https://raw.githubusercontent.com/yuanbit/FinBERT-QA/6522b8c9059335f0d71dc05d3ddc1dd461c82e29/data/"
FINQA = "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/"
# (đường dẫn trong data/, URL, sha256)
FILES = [
    ("raw/FiQA_train_doc_final.tsv", FIQA + "raw/FiQA_train_doc_final.tsv",
     "79f0c6a24cfcb53a74336a61a7092a96ccec3ab023e8cf6f82b96c6bf729a263"),
    ("raw/FiQA_train_question_final.tsv", FIQA + "raw/FiQA_train_question_final.tsv",
     "789f73bfe4b4b849f50aae01e982254e50ef8c906a3c53d41bd63605e199df92"),
    ("raw/FiQA_train_question_doc_final.tsv", FIQA + "raw/FiQA_train_question_doc_final.tsv",
     "c71ab7a66873d92529ac159899f5eb728a0b18a88105b4a101f97283f492affa"),
    ("id_to_text/qid_to_text.pickle", FIQA + "id_to_text/qid_to_text.pickle",
     "c412e4e37d7e98382ad7610f733ee10276e8fd0951fcd528b7c71bad729837b2"),
    ("id_to_text/docid_to_text.pickle", FIQA + "id_to_text/docid_to_text.pickle",
     "146be9380b90bb2cd612f76ebe7e044f840b2b923fa9f17a131d12bf1a860a31"),
    ("pickle/train_set_50.pickle", FIQA + "data_pickle/train_set_50.pickle",
     "d3b5a60e8875286d0ca860e957fecdb9a15df9b85a8d5637baf8d309615fb257"),
    ("pickle/valid_set_50.pickle", FIQA + "data_pickle/valid_set_50.pickle",
     "c8a40c929e9e1af68236ea31c0dee2e1bdeca8a46425e42ee3486bf030ad04b5"),
    ("pickle/test_set_50.pickle", FIQA + "data_pickle/test_set_50.pickle",
     "e010f76c2ea698df20d778404bc088eceb948c0898edd54899a4f68c1acdd389"),
    ("pickle/labels.pickle", FIQA + "data_pickle/labels.pickle",
     "33f972c8054db3342839bc5cc9be61388135c49a032ac18ba9ace0e4a19b246b"),
    ("finqa/train.json", FINQA + "train.json",
     "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6"),
    ("finqa/dev.json", FINQA + "dev.json",
     "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51"),
    ("finqa/test.json", FINQA + "test.json",
     "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc"),
]


def main():
    failed = 0
    for rel, url, digest in FILES:
        path = DATA / rel
        if path.exists():
            ok = hashlib.sha256(path.read_bytes()).hexdigest() == digest
            print("đã có  " if ok else "KHÁC   ", rel)
            failed += not ok
            continue
        print("đang tải", rel, flush=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            content = r.read()
        if hashlib.sha256(content).hexdigest() != digest:
            print("SAI sha256, không lưu:", rel)
            failed += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    sys.exit(f"{failed} file có vấn đề" if failed else 0)


if __name__ == "__main__":
    main()
