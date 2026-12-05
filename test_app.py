from app import rank, chunks

def test_rank():
    assert rank([[1,0],[0,1]], [0,1], 1) == [1]

def test_chunk_overlap(tmp_path):
    p = tmp_path / "doc.txt"
    p.write_text("a b c d e")
    assert chunks(p, 3, 1)[1]["text"] == "c d e"
